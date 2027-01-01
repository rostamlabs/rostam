// SPDX-License-Identifier: Apache-2.0

package vector

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
)

// A persistent index without a write-ahead log changes its mapped vector file in
// place, while its sidecar is written only by a save. A slot of a saved point
// that is reused after the save would leave, after a kill, the new vector under
// the saved point's id. So before the first overwrite of such a slot its saved
// vector is copied to an undo file beside the sidecar, and an open puts the
// copies back, which returns the vectors to the state the sidecar describes.
//
// The file is [save id][record...], a record being [slot u32][crc32c u32][dim x
// f32] in little-endian. The save id names the one save the records belong to:
// any other file is ignored, so a stop between a save and the removal of the old
// file does no harm.
// Nothing is synced, as with the mapped file itself: this covers a killed
// process, not a power loss.

const (
	undoExt     = ".undo"
	undoRecHead = 8
)

// saveIDMagic precedes the save id at the end of a sidecar. Its first byte is 0
// because the IVF-PQ trailer reads a byte past its end, where 0 and EOF both mean
// "no rotation"; every other reader ignores what follows its last block.
var saveIDMagic = [8]byte{0, 'R', 'S', 'A', 'V', 'E', 'I', 'D'}

type saveID [16]byte

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// writeSaveID ends a sidecar with a fresh save id and returns it.
func writeSaveID(w io.Writer) (saveID, error) {
	var id saveID
	if _, err := rand.Read(id[:]); err != nil {
		return id, err
	}
	_, err := w.Write(append(saveIDMagic[:], id[:]...))
	return id, err
}

// saveIDOf returns the save id of a sidecar. One written before save ids existed
// is named by its contents.
func saveIDOf(sidecar []byte) saveID {
	var id saveID
	if at := len(sidecar) - len(saveIDMagic) - len(id); at >= 0 && bytes.Equal(sidecar[at:at+len(saveIDMagic)], saveIDMagic[:]) {
		copy(id[:], sidecar[at+len(saveIDMagic):])
		return id
	}
	sum := sha256.Sum256(sidecar)
	copy(id[:], sum[:])
	return id
}

// undoLog keeps the saved vectors of slots reused since the last save. Guarded
// by the index lock, like the arena it belongs to.
type undoLog struct {
	path  string
	id    saveID
	saved []uint64 // bitset: slots whose vector on disk is the saved one
	f     *os.File // nil until the first record of this save
	off   int64
	buf   []byte
}

// startUndo makes the arena protect every slot the sidecar at metaPath, just
// written or opened, has a point in: all but the free ones.
func (a *arena) startUndo(metaPath string, id saveID) {
	a.stopUndo()
	if a.vecsDropped {
		return // no mapped vectors, and no more inserts
	}
	n := a.Capacity()
	u := &undoLog{path: metaPath + undoExt, id: id, saved: make([]uint64, (n+63)/64)}
	for i := range u.saved {
		u.saved[i] = math.MaxUint64
	}
	if r := n % 64; r != 0 {
		u.saved[len(u.saved)-1] = 1<<r - 1
	}
	for _, s := range a.free {
		u.saved[s/64] &^= 1 << (s % 64)
	}
	a.undo = u
}

func (a *arena) stopUndo() {
	if a.undo != nil && a.undo.f != nil {
		_ = a.undo.f.Close()
	}
	a.undo = nil
}

// keepSaved copies slot's vector to the undo file if it is still the saved one.
// It must succeed before the slot is overwritten.
func (a *arena) keepSaved(slot uint32) error {
	u := a.undo
	if u == nil || a.vecsDropped || int(slot/64) >= len(u.saved) || u.saved[slot/64]&(1<<(slot%64)) == 0 {
		return nil
	}
	if err := u.write(slot, a.Vec(slot)); err != nil {
		return fmt.Errorf("vector: keeping the saved vector of a reused slot: %w", err)
	}
	u.saved[slot/64] &^= 1 << (slot % 64)
	return nil
}

// keepNextSaved is keepSaved for the slot the next Insert takes, which is
// reclaimed when reclaiming is set (the caller frees it just before).
func (a *arena) keepNextSaved(reclaimed uint32, reclaiming bool) error {
	if a.undo == nil {
		return nil
	}
	slot := reclaimed
	if !reclaiming {
		if n := len(a.free); n > 0 {
			slot = a.free[n-1]
		} else {
			return nil // a new slot, past every saved one
		}
	}
	return a.keepSaved(slot)
}

// keepAllSaved is keepSaved for every slot.
func (a *arena) keepAllSaved() error {
	if a.undo == nil {
		return nil
	}
	for slot := range uint32(len(a.undo.saved) * 64) { //nolint:gosec // slots are u32
		if err := a.keepSaved(slot); err != nil {
			return err
		}
	}
	return nil
}

func (u *undoLog) write(slot uint32, vec []float32) error {
	if u.f == nil {
		f, err := os.OpenFile(u.path, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o600)
		if err != nil {
			return err
		}
		if _, err := f.WriteAt(u.id[:], 0); err != nil {
			_ = f.Close()
			return err
		}
		u.f, u.off = f, int64(len(u.id))
	}
	u.buf = binary.LittleEndian.AppendUint32(u.buf[:0], slot)
	u.buf = append(u.buf, 0, 0, 0, 0)
	for _, x := range vec {
		u.buf = binary.LittleEndian.AppendUint32(u.buf, math.Float32bits(x))
	}
	binary.LittleEndian.PutUint32(u.buf[4:], undoSum(u.buf))
	// A failed write leaves at most a torn record, which the next one overwrites.
	if _, err := u.f.WriteAt(u.buf, u.off); err != nil {
		return err
	}
	u.off += int64(len(u.buf))
	return nil
}

func undoSum(rec []byte) uint32 {
	return crc32.Update(crc32.Checksum(rec[:4], castagnoli), castagnoli, rec[undoRecHead:])
}

// publishSidecar atomically renames a written sidecar into place and protects
// what it describes. That starts at the rename and not at the directory sync: a
// killed process leaves the renamed file even when the sync failed.
func (a *arena) publishSidecar(tmp, metaPath string, id saveID) error {
	if err := os.Rename(tmp, metaPath); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	a.startUndo(metaPath, id)
	_ = os.Remove(metaPath + undoExt) // of the save before; ignored if it stays
	dir := filepath.Dir(metaPath)
	if err := syncDirf(dir); err != nil {
		return fmt.Errorf("vector: fsync dir %s: %w", dir, err)
	}
	return nil
}

// applyUndo puts the vectors kept since the save id back into the just mapped
// arena and returns how many there were. A torn last record was never followed
// by its overwrite, so reading stops there. The file can be as large as the
// vectors, so it is streamed.
func (a *arena) applyUndo(metaPath string, id saveID) (int, error) {
	fail := func(err error) (int, error) {
		return 0, fmt.Errorf("vector: reading the saved vectors of reused slots: %w", err)
	}
	f, err := os.Open(metaPath + undoExt)
	if errors.Is(err, os.ErrNotExist) {
		return 0, nil
	}
	if err != nil {
		return fail(err)
	}
	defer func() { _ = f.Close() }()
	r := bufio.NewReaderSize(f, 1<<16)
	// full reads len(b) bytes, or reports that the file ends before.
	full := func(b []byte) (bool, error) {
		_, err := io.ReadFull(r, b)
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return false, nil
		}
		return err == nil, err
	}
	var of saveID
	if ok, err := full(of[:]); err != nil {
		return fail(err)
	} else if !ok || of != id {
		return 0, nil // of another save
	}
	n, rec := 0, make([]byte, undoRecHead+4*a.dim)
	for {
		ok, err := full(rec)
		if err != nil {
			return fail(err)
		}
		slot := binary.LittleEndian.Uint32(rec)
		if !ok || binary.LittleEndian.Uint32(rec[4:]) != undoSum(rec) || int(slot) >= a.Capacity() {
			break
		}
		vec := a.Vec(slot)
		for i := range vec {
			vec[i] = math.Float32frombits(binary.LittleEndian.Uint32(rec[undoRecHead+4*i:]))
		}
		n++
	}
	if n > 0 {
		slog.Warn("vector: an unclean stop left changes newer than the last save; the saved vectors were put back. Any points added or replaced after the last save are lost",
			"sidecar", metaPath, "vectors", n)
	}
	return n, nil
}

// removeSidecar removes a sidecar and its undo file.
func removeSidecar(metaPath string) {
	_ = os.Remove(metaPath)
	_ = os.Remove(metaPath + undoExt)
}
