// SPDX-License-Identifier: Apache-2.0

package vector

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"
)

// Write-ahead log for crash durability between checkpoints.
//
// A Persistent collection is durable only as of its last Flush (which writes the
// SavePersist sidecar + msyncs the mmap files). Ops applied since then live only
// in (un-synced) mmap pages and would be lost on a hard crash. With a WAL, each
// successful Insert/Delete is appended and fsync'd before the call returns, so
// on reopen the index is recovered by openPersist(checkpoint) + replaying the
// WAL tail. Flush rotates the WAL (truncates it) once the checkpoint subsumes it.
//
// Records are length+CRC framed so a torn final record from a crash mid-append
// is detected on replay and cut off before the log is appended to again — the
// last fsync'd record is the durability boundary. Damage anywhere else refuses
// the open (ErrLogDamaged; see replayFramed). The log is logical (it stores the Insert/Delete operation, not graph
// edges); replay re-applies via the normal index paths, yielding a valid index
// containing every committed vector.

type walRecType uint8

const (
	walInsert walRecType = 1
	walDelete walRecType = 2
	// walSetPayload logs an in-place payload mutation as the RESULTING full
	// payload (op-agnostic: set-merge/overwrite/delete-keys/clear all reduce to
	// "this is the new payload"). Replay = SetMetadata + payloadIdx.reindex.
	//
	// BACKWARD-COMPAT CAVEAT: this tag is ADDITIVE (3, never reused). An OLD
	// replayer that predates it hits the default case in replayRecord and treats
	// the unknown tag as a torn/malformed record, STOPPING replay there — so any
	// insert/delete records written AFTER a payload-update in a dense WAL-mode
	// collection are lost on a downgraded binary. This only affects dense
	// WAL-mode collections (the cluster-Raft path is unaffected — Raft is the
	// durability authority there). Upgrade all binaries before writing payload
	// updates to a WAL-mode collection.
	walSetPayload walRecType = 3
)

// maxWALRecord bounds a single record's payload, rejecting a garbage/torn length
// during replay rather than allocating wildly.
const maxWALRecord = 64 << 20

// walRecordLimit is the largest record payload an append writes: maxWALRecord,
// the most replay reads back. A variable so tests can lower it.
var walRecordLimit = maxWALRecord

// ErrWALRecordTooLarge is returned for a write refused BEFORE it applies because
// its log record would exceed what replay reads back (maxWALRecord): a
// multi-vector document. Nothing changed and the log stays healthy, so it is the
// caller's mistake. A record found too large only at the append itself was
// already applied in memory: that is not this error. The log is poisoned as for
// a failed write and the write returns an error matching ErrWALPoisoned.
var ErrWALRecordTooLarge = errors.New("vector: write-ahead log record too large")

// wal is an append-only operation log. The file WRITE (framing + os.Write) is
// serialized by mu (the file offset / append position is not concurrency-safe
// otherwise). The fsync, however, is GROUP-COMMITTED outside mu (see appendFramed)
// so concurrent appends share one fsync and a write can overlap the prior fsync.
//
// CONCURRENCY MODEL (Step-0 finding): today every appendFramed caller holds the
// per-collection opMu across {engine apply + WAL append} (dense Collection,
// NamedCollection, MultiVectorIndex), and each collection owns a DISTINCT wal
// (one openWAL per collection, never shared). So a single wal instance currently
// sees only ONE appender at a time — the group-commit machinery below is correct
// and ready, but degenerates to per-op fsync until a caller releases opMu before
// the commit-wait (the throughput follow-up). The machinery is written so it is
// arrival-safe the moment concurrency reaches one wal: no writer is ever woken by
// a Sync whose target was captured BEFORE that writer's bytes hit the file.
//
// The framing/fsync/truncate/replay-loop (appendFramed, replayFramed, truncate)
// is the family-AGNOSTIC core: it knows only opaque framed payloads. Per-family
// record codecs (dense's appendInsertStaged/.../replayWAL below; named/MV elsewhere)
// build their own record bytes and layer on this shared core.
//
// GROUP-COMMIT (batch-on-contention, leader-fsync), durability invariant: an ack
// MUST mean fsynced. Two phases:
//
//   - WRITE phase (under mu): append [len][crc][payload], then bump writeSeq (a
//     monotonic counter of "bytes durably positioned in the file, awaiting a
//     covering sync"). The writer records its own seq = the post-write writeSeq.
//   - COMMIT-WAIT phase (under syncMu, mu released so writes overlap the fsync):
//     the writer blocks until syncedSeq >= its seq, i.e. a Sync() whose target
//     was captured AT OR AFTER its bytes were written has completed. The first
//     waiter with no sync in flight becomes the SYNCER: under syncMu it captures
//     target = writeSeq (a snapshot of all bytes written so far — the leader's
//     fsync covers exactly these), releases syncMu, runs f.Sync() (NOT holding mu
//     OR syncMu, so other writers can keep appending), then re-takes syncMu, sets
//     syncedSeq = max(syncedSeq, target), and broadcasts. Followers whose seq <=
//     target are now satisfied (their bytes were written before target was
//     captured, so this Sync covered them) and return; the rest pick a new syncer
//     for the NEXT flight (their bytes arrived after this target was captured).
//
// ARRIVAL-SAFE RULE (the crux, mirrors shard/readindex_coalesce batch-then-capture):
// target is captured (under syncMu) as the writeSeq AT THAT MOMENT; the syncer's
// Sync covers every byte written before the capture. A writer's seq was assigned
// when ITS bytes were written (under mu). So syncedSeq >= seq  ⟺  the satisfying
// Sync's target was captured at-or-after this writer's bytes existed in the file
// ⟺ that Sync covered them. We NEVER wake a writer with a Sync captured before its
// write. truncate() (Flush rotation) also advances syncedSeq: after a checkpoint
// that subsumes the truncated log, every already-written op is durable via the
// checkpoint, so its commit-wait is satisfiable by the truncate's own Sync.
type wal struct {
	mu     sync.Mutex // serializes the file WRITE (append) only — NOT held across fsync
	f      *os.File
	noSync bool

	// Group-commit state. syncMu guards writeSeq/syncedSeq/syncing; cond signals
	// waiters when a Sync completes. A separate mutex from mu so a writer can hold
	// mu for the (fast) write and then contend only on syncMu for the commit-wait,
	// while the leader's f.Sync() runs holding NEITHER.
	syncMu    sync.Mutex
	cond      *sync.Cond
	writeSeq  uint64 // monotonic count of records written (bytes positioned in file)
	syncedSeq uint64 // highest writeSeq covered by a completed Sync (or truncate)
	syncing   bool   // a leader is currently running f.Sync()

	// poisoned is a TERMINAL latch tripped on the FIRST failed write (see
	// writeFrameLocked) or f.Sync() failure (in commitWait or truncate). For the
	// fsync it exists because of fsyncgate: on a failed
	// fsync, the kernel may DISCARD the sync's dirty pages, and a SUBSEQUENT
	// f.Sync() on the same file can then return SUCCESS having synced nothing
	// (the post-4.13 Linux behavior; the PostgreSQL PANIC-on-fsync-failure
	// case). If the next writer became fsync leader and retried Sync() after a
	// failure, it could be acked on bytes the kernel already dropped — silently
	// breaking the ack-implies-fsynced invariant this file's doc promises.
	//
	// So the WAL fails CLOSED: once poisoned, every append/commit-wait entry
	// point returns ErrWALPoisoned rather than a false success, and no writer is
	// ever allowed to retry the failed Sync. It is cleared ONLY by a fresh
	// reopen (openWAL constructs a new struct → zero-value false), because only
	// a new file handle re-establishes a known-good durability path; a
	// truncate() that happens to Sync() successfully does NOT clear it (the
	// underlying device may still be bad — see truncate). Set once under the
	// leader's post-Sync syncMu; read lock-free via atomic so the hot append
	// path gates cheaply. Mirrors arena.poisoned's terminal-latch discipline.
	poisoned atomic.Bool

	// Test hooks (nil in production). onSync runs under syncMu just before the
	// post-Sync broadcast (counts completed Sync/truncate flushes — group-commit
	// observability). beforeSync runs in the leader AFTER target is captured and
	// syncMu is released but BEFORE f.Sync(); a test can block here to deterministically
	// park followers behind one in-flight flight (proving batch-on-contention).
	onSync     func()
	beforeSync func()
	// writeHook, when set, replaces w.f.Write in the append path so a test can
	// land a short write (e.g. ENOSPC partway through a frame).
	writeHook func(f *os.File, p []byte) (int, error)
}

// ErrWALPoisoned is returned by every write to a log-backed collection, and by
// every checkpoint of one, once its log has been poisoned: by a failed write
// (a full disk, an I/O error), a record of an applied write too large to append,
// a failed durable bulk build (see CollectionStore.BuildStaged) or a failed fsync
// (fsyncgate — see the poisoned field). The log accepts no further writes or acks until the process is
// restarted and the store reopened; the caller must surface this so a
// delete/insert is reported failed rather than falsely acked on bytes that may
// never have reached disk.
var ErrWALPoisoned = errors.New("vector: write-ahead log refuses writes after a failed write or sync; restart the process to recover")

// openWAL opens (creating if absent) the WAL at path for appending. Replay the
// existing contents with replayWAL BEFORE calling this if recovering. The
// returned wal starts UN-poisoned (zero-value latch) — a fresh open is the only
// way a poisoned WAL recovers (see the poisoned field).
func openWAL(path string, noSync bool) (*wal, error) {
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE|os.O_APPEND, 0o600) //nolint:gosec // caller-supplied path
	if err != nil {
		return nil, err
	}
	// The log's own fsyncs do not cover its directory entry, which power loss can
	// drop along with every write acknowledged since. Synced on every open, not
	// only on creation: an earlier process may have died between the two.
	if !noSync {
		if err := syncDirf(filepath.Dir(path)); err != nil {
			_ = f.Close()
			return nil, fmt.Errorf("vector: fsync dir %s: %w", filepath.Dir(path), err)
		}
	}
	w := &wal{f: f, noSync: noSync}
	w.cond = sync.NewCond(&w.syncMu)
	return w, nil
}

// appendInsertStaged logs a successful Insert. ttl is stored as milliseconds;
// replayed TTLs are measured from recovery time (a bounded inaccuracy after a crash).
//
// version is the point's resulting version, appended as a TRAILING optional block
// AFTER the sparse vector so the encoding is byte-identical to the pre-CAS format
// when version is 0 (writeOptVersion writes a single 0 flag byte) and
// FORWARD/BACKWARD safe: a replayer predating the block stops after the sparse
// vector (per-record framing isolates trailing bytes); a NEW replayer reading an
// OLD record (no trailing block) treats the missing block as version 0 (replay
// then defaults a fresh insert to 1).
// keyExpires carries the resulting per-key ABSOLUTE unix-millis payload deadlines
// (key -> deadline) the engine computed at insert. It is appended as a TRAILING
// optional block AFTER the version block (so an OLD record with only the version
// block replays unchanged, and an OLD replayer stops after the version per the
// per-record framing) — byte-identical to the pre-per-key-TTL encoding when the
// map is empty (writeOptKeyExpires writes a single 0 flag byte, like
// writeOptVersion). Replay restores the absolute map VERBATIM (NOT recomputed) so
// pending key deadlines survive a crash time-stable.
//
// WRITE phase only (see appendFramedStaged): it returns the assigned commit
// sequence instead of blocking on the fsync, so the caller can release opMu before
// waiting and group-commit with concurrent writers. The caller MUST
// commitWaitStaged(seq). There is deliberately no blocking wrapper — every insert
// record goes through the staged pair (see appendSetPayloadStaged for the rule).
func (w *wal) appendInsertStaged(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyExpires map[string]uint64, version uint64) (uint64, error) {
	var buf bytes.Buffer
	buf.WriteByte(byte(walInsert))
	_ = writeU64(&buf, id)
	_ = writeU64(&buf, uint64(ttl.Milliseconds())) //nolint:gosec
	_ = writeU32(&buf, uint32(len(vec)))           //nolint:gosec
	for _, f := range vec {
		_ = writeF32(&buf, f)
	}
	if err := writeOptMeta(&buf, meta); err != nil {
		return 0, err
	}
	if sparse == nil {
		buf.WriteByte(0)
	} else {
		buf.WriteByte(1)
		_ = writeU32(&buf, uint32(len(sparse.Indices))) //nolint:gosec
		for i, d := range sparse.Indices {
			_ = writeU32(&buf, d)
			_ = writeF32(&buf, sparse.Values[i])
		}
	}
	writeOptVersion(&buf, version)
	writeOptKeyExpires(&buf, keyExpires)
	return w.appendFramedStaged(buf.Bytes())
}

// writeOptVersion writes the optional per-point-version block: a 1-byte present
// flag, then (when present) a u64 version. A 0 version writes only the 0 flag
// (byte-identical to the pre-CAS format). readOptVersion is its inverse and
// tolerates EOF (old records have no block) by returning (0, true).
func writeOptVersion(buf *bytes.Buffer, version uint64) {
	if version == 0 {
		buf.WriteByte(0)
		return
	}
	buf.WriteByte(1)
	_ = writeU64(buf, version)
}

// readOptVersion is the inverse of writeOptVersion. It tolerates EOF (an OLD
// record predating the version block) by returning (0, true) — replay then
// defaults the version (a fresh insert → 1, a payload restore → leave as-is). A
// malformed block (flag present but truncated body) returns (0, false), and
// replay fails with ErrLogDamaged.
func readOptVersion(r io.Reader) (uint64, bool) {
	var flag [1]byte
	if _, err := io.ReadFull(r, flag[:]); err != nil {
		return 0, true // EOF: old record without the trailing block
	}
	if flag[0] == 0 {
		return 0, true
	}
	v, err := readU64(r)
	if err != nil {
		return 0, false
	}
	return v, true
}

// writeOptMeta writes the optional-metadata encoding shared by appendInsertStaged
// and appendSetPayloadStaged: a 1-byte present flag, then (when present) a u32 key count
// followed by each [string key][Value]. readOptMeta is its exact inverse.
//
// IT RETURNS THE ENCODE ERROR, AND EVERY CALLER MUST FAIL THE APPEND ON IT.
// writeValue can fail — today only for a ValueRecord above maxRecordValueBytes —
// and it fails AFTER it has already emitted the value's kind byte, so a record
// built past that point is self-inconsistent: readOptMeta answers false for it,
// which replay reads as a torn record and answers with errStopReplay, DISCARDING
// every acknowledged write logged after it. Discarding the error here (as this
// function used to) turned one rejected value into unbounded acked-write loss on
// the next restart. Callers build into a local bytes.Buffer and only hand it to
// appendFramedStaged at the end, so returning early here means no byte of the
// half-built record ever reaches the log. checkRecordValues rejects the same
// payload at ingest, before any state change; this is the durability backstop for
// any path that reaches the codec anyway (WAL replay, restore, reshard copy).
func writeOptMeta(buf *bytes.Buffer, meta Metadata) error {
	if meta == nil {
		buf.WriteByte(0)
		return nil
	}
	buf.WriteByte(1)
	_ = writeU32(buf, uint32(len(meta))) //nolint:gosec
	for k, v := range meta {
		_ = writeString(buf, k)
		if err := writeValue(buf, v); err != nil {
			return err
		}
	}
	return nil
}

// appendSetPayloadStaged logs an in-place payload mutation as the resulting full
// payload under one op-agnostic record (walSetPayload). The meta encoding is
// IDENTICAL to appendInsertStaged's (writeOptMeta), so replay reuses readOptMeta. A
// nil meta encodes a cleared payload.
//
// keyExpires carries the resulting per-key ABSOLUTE unix-millis deadlines (key
// -> deadline). It is appended as a TRAILING optional block AFTER the meta so
// the encoding is byte-identical to the pre-TTL format when the map is empty
// (writeOptKeyExpires writes a single 0 flag byte) and FORWARD/BACKWARD safe: a
// replayer that predates the block stops after the meta (trailing bytes unread,
// per-record framing isolates them); a NEW replayer reading an OLD record (no
// trailing block) treats the missing block as "no per-key TTL" (readOptKeyExpires
// returns nil,true on EOF).
//
// WRITE phase only (see appendFramedStaged): it returns the assigned commit
// sequence instead of blocking on the fsync, so payloadOpCAS can release opMu
// before waiting and group-commit with concurrent writers. The caller MUST
// commitWaitStaged(seq).
//
// THE RULE: a per-family blocking wrapper exists iff production calls it. No
// family has one any more — every record type (insert, delete, setPayload, named
// insert, MV add) goes through the staged pair, so NO production code path holds
// an ordering lock across an fsync. appendInsert/appendNamedInsert/appendMVAdd
// were deleted when the insert-family restore/reshard paths converted. Only the
// family-agnostic core appendFramed survives, and only as the synchronous
// composition the group-commit tests drive directly (see wal_group_commit_test.go);
// production reaches the log exclusively through appendFramedStaged.
func (w *wal) appendSetPayloadStaged(id uint64, meta Metadata, keyExpires map[string]uint64, version uint64) (uint64, error) {
	var buf bytes.Buffer
	buf.WriteByte(byte(walSetPayload))
	_ = writeU64(&buf, id)
	if err := writeOptMeta(&buf, meta); err != nil {
		return 0, err
	}
	writeOptKeyExpires(&buf, keyExpires)
	writeOptVersion(&buf, version) // trailing version block (byte-identical when 0)
	return w.appendFramedStaged(buf.Bytes())
}

// writeOptKeyExpires writes the optional per-key-deadline block: a 1-byte present
// flag, then (when present) a u32 count followed by each [string key][u64
// absolute-deadline]. An empty map writes only the 0 flag (byte-identical to the
// pre-TTL format). readOptKeyExpires is its inverse and tolerates EOF (old
// records have no block) by returning nil.
func writeOptKeyExpires(buf *bytes.Buffer, ke map[string]uint64) {
	if len(ke) == 0 {
		buf.WriteByte(0)
		return
	}
	buf.WriteByte(1)
	_ = writeU32(buf, uint32(len(ke))) //nolint:gosec
	for k, dl := range ke {
		_ = writeString(buf, k)
		_ = writeU64(buf, dl)
	}
}

// appendDeleteStaged logs a successful Delete, WRITE phase only (see
// appendFramedStaged): it returns the assigned commit sequence and the caller
// waits on it outside opMu.
//
// Its callers, DeleteCAS / DeleteCASAt, commitWaitStaged the returned seq. An
// upsert never logs a delete: a replace is ONE insert record (see
// Collection.upsertLogged), so no crash can land between a delete and the
// insert that was meant to follow it.
func (w *wal) appendDeleteStaged(id uint64) (uint64, error) {
	var buf bytes.Buffer
	buf.WriteByte(byte(walDelete))
	_ = writeU64(&buf, id)
	return w.appendFramedStaged(buf.Bytes())
}

// appendFramed is the family-AGNOSTIC append core in its BLOCKING form: it
// serializes appends on w.mu and writes [payloadLen u32][crc32 u32][payload],
// fsyncing (unless noSync) before returning so the record is durable at the
// durability boundary. payload is an opaque, already-encoded record body.
//
// NO PRODUCTION CALLER: every family now goes through appendFramedStaged +
// commitWaitStaged (see appendSetPayloadStaged's rule note), so no ordering lock
// is ever held across an fsync. This blocking composition is retained solely as
// the group-commit tests' driver — they need a single call that appends AND waits
// in order to exercise leader-fsync batching (wal_group_commit_test.go). Do NOT
// call it from production code; use the staged pair.
func (w *wal) appendFramed(payload []byte) error {
	if w.poisoned.Load() {
		return ErrWALPoisoned // fast fail-closed: a prior failed write or fsync poisoned the log.
	}
	// WRITE phase: under mu, append the framed record and assign this writer's
	// commit sequence (the post-write writeSeq). mu is released BEFORE the fsync so
	// a concurrent appender can overlap this writer's commit-wait, and a leader's
	// f.Sync() never holds mu.
	w.mu.Lock()
	// AUTHORITATIVE fail-closed re-check under w.mu (see appendFramedStaged): a
	// leader may have poisoned the WAL after the early check above; never write a
	// new record into a poisoned log.
	if w.poisoned.Load() {
		w.mu.Unlock()
		return ErrWALPoisoned
	}
	if err := w.writeFrameLocked(payload); err != nil {
		w.mu.Unlock()
		return err
	}
	// Assign the commit sequence under syncMu (ordered against syncedSeq updates)
	// while still holding mu (so writeSeq increments in the same order bytes were
	// appended). The bytes are now positioned in the file; this record is durable
	// once a Sync whose target was captured at-or-after this point completes.
	w.syncMu.Lock()
	w.writeSeq++
	mySeq := w.writeSeq
	w.syncMu.Unlock()
	w.mu.Unlock()

	if w.noSync {
		return nil // noSync path unchanged: write only, no fsync, no commit-wait.
	}
	return w.commitWait(mySeq)
}

// writeFrameLocked appends [payloadLen u32][crc32 u32][payload]. Caller holds
// w.mu.
//
// A FAILED WRITE POISONS THE LOG. A write that fails (ENOSPC, EIO) may have
// landed part of the frame. If the log kept accepting appends, later records
// would be written, fsynced and acknowledged BEHIND those partial bytes, and the
// next open would refuse the log as damaged (a complete record follows bad
// bytes), stranding every one of those acknowledged writes. So the first failed
// write trips the same terminal latch as a failed fsync: no later append is
// accepted and no waiter is acknowledged until a reopen. The partial bytes are
// then cut back (best effort, still under w.mu so no other frame is behind them);
// if the cut fails they stay at the end of the file, where the next open's
// replay reads them as a torn tail and cuts them itself.
//
// Poisoning rather than cutting and carrying on is the safer choice with group
// commit: the device has just refused a write, and a writer whose complete bytes
// precede the failed frame is at worst told its write failed (it may still
// replay — the same at-least-once outcome as an errored in-flight write), never
// acknowledged on bytes that a later open could refuse.
func (w *wal) writeFrameLocked(payload []byte) error {
	var hdr [8]byte
	binary.BigEndian.PutUint32(hdr[0:4], uint32(len(payload))) //nolint:gosec
	binary.BigEndian.PutUint32(hdr[4:8], crc32.ChecksumIEEE(payload))
	n, err := w.write(hdr[:])
	if err == nil {
		var m int
		m, err = w.write(payload)
		n += m
	}
	if err == nil {
		return nil
	}
	w.poisoned.Store(true)
	if n > 0 {
		if st, serr := w.f.Stat(); serr == nil && st.Size() >= int64(n) {
			_ = truncateFile(w.f.Name(), st.Size()-int64(n), false)
		}
	}
	return err
}

// truncateFile sets the size of the file at path through a handle of its own,
// opened write-only, and fsyncs that handle when sync is set.
//
// The log's own handle cannot do it on Windows: it is opened O_APPEND, and Go's
// Windows open drops FILE_WRITE_DATA from an append handle (syscall.Open keeps
// only FILE_APPEND_DATA), so SetFileInformationByHandle(FileEndOfFileInfo) on it
// fails with access denied. A plain O_WRONLY handle has GENERIC_WRITE. Writes
// through the append handle still land at the new end of file. On Linux
// ftruncate and fsync act on the inode, so the second handle changes nothing
// about durability; the callers still fsync the log's own handle afterwards.
func truncateFile(path string, size int64, sync bool) error {
	f, err := os.OpenFile(path, os.O_WRONLY, 0) //nolint:gosec // the log's own path
	if err != nil {
		return err
	}
	err = f.Truncate(size)
	if err == nil && sync {
		err = f.Sync()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

func (w *wal) write(p []byte) (int, error) {
	if w.writeHook != nil {
		return w.writeHook(w.f, p)
	}
	return w.f.Write(p)
}

// appendFramedStaged is appendFramed's WRITE phase only: identical bytes,
// identical ordering under w.mu, but it returns the assigned commit sequence
// instead of blocking on the durability wait. The caller MUST eventually call
// commitWaitStaged(seq) (directly or via a later staged write whose own wait
// covers this seq) so every staged write is either waited on or provably subsumed by a
// later one on the SAME wal — the durability contract from appendFramed still
// applies, just decoupled from the caller's lock hold time. This is the
// STAGED half of the split-commit optimization described in the wal type doc:
// callers hold their ordering lock (opMu) across {apply + this WRITE phase}
// only, then release it and call commitWaitStaged outside the lock so
// concurrent writers' commit-waits overlap and the leader-fsync actually
// batches them.
func (w *wal) appendFramedStaged(payload []byte) (uint64, error) {
	if w.poisoned.Load() {
		return 0, ErrWALPoisoned // fast fail-closed: a prior failed write or fsync poisoned the log.
	}
	w.mu.Lock()
	// AUTHORITATIVE fail-closed check, under w.mu: a sync leader can poison the WAL
	// (in commitWait) between the early check above and here. Re-check before
	// writing ANY bytes so a poisoned WAL never appends a new record.
	//
	// This does NOT close the window where a write's bytes are appended while an
	// in-flight leader Sync (running under NEITHER lock — that overlap is the whole
	// point of group commit) then fails and poisons: such a writer's commitWait
	// returns ErrWALPoisoned, so it is NEVER acked, but its bytes are already in the
	// file and may replay on reopen. That is intended at-least-once semantics for an
	// errored/in-flight write — identical to a crash mid-append — NOT a false ack.
	// Durability is promised only for a write that returned nil: syncedSeq advances
	// solely after a SUCCESSFUL Sync (see commitWait), so no errored write is ever
	// acknowledged. Closing this residual would require serializing appends through
	// f.Sync(), which would destroy group commit.
	if w.poisoned.Load() {
		w.mu.Unlock()
		return 0, ErrWALPoisoned
	}
	if len(payload) > walRecordLimit {
		// Replay could not read it back. The caller has applied it in memory,
		// so the log is poisoned: no checkpoint may make it permanent, and a
		// reopen holds the logged state. Nothing is written. Reported as the
		// poisoned log, a server fault, never as ErrWALRecordTooLarge: that one
		// tells the caller the write was refused and nothing changed.
		w.poisoned.Store(true)
		w.mu.Unlock()
		return 0, fmt.Errorf("%w: an applied write's log record takes %d bytes, the limit is %d", ErrWALPoisoned, len(payload), walRecordLimit)
	}
	if err := w.writeFrameLocked(payload); err != nil {
		w.mu.Unlock()
		return 0, err
	}
	w.syncMu.Lock()
	w.writeSeq++
	mySeq := w.writeSeq
	w.syncMu.Unlock()
	w.mu.Unlock()
	return mySeq, nil
}

// commitWaitStaged is commitWait honoring the noSync bypass: in noSync mode
// appendFramedStaged never arranged a covering Sync (mirroring appendFramed's
// own noSync short-circuit), so waiting on syncedSeq would block forever.
// Staged callers use this instead of calling commitWait directly.
func (w *wal) commitWaitStaged(seq uint64) error {
	if seq == 0 {
		return nil // nothing was staged (e.g. a no-op delete) — a success, even poisoned.
	}
	if w.noSync {
		return nil
	}
	return w.commitWait(seq)
}

// commitWait blocks until a Sync (or a log-subsuming truncate) covering this
// writer's bytes (seq) has completed, then returns its result. The first arriver
// with no sync in flight becomes the SYNCER (leader-fsync); the rest fold into its
// flight (those whose bytes it covers) or wait for the next flight. f.Sync() runs
// holding NEITHER mu NOR syncMu so writes overlap the in-flight fsync.
func (w *wal) commitWait(seq uint64) error {
	if seq == 0 {
		// A no-op write (nothing staged) touches no durability, so the wait itself
		// succeeds even on a poisoned WAL. (A mutator of a poisoned log never gets
		// here: it is refused before it applies, by refuseWrite.)
		return nil
	}
	w.syncMu.Lock()
	for {
		if w.poisoned.Load() {
			// Fail closed: a prior fsync failed and may have dropped its dirty
			// pages. Do NOT retry Sync() (a retry can falsely succeed) and do NOT
			// ack. A follower woken by the poisoning leader's broadcast lands here.
			w.syncMu.Unlock()
			return ErrWALPoisoned
		}
		if w.syncedSeq >= seq {
			w.syncMu.Unlock() // a completed Sync already covered our bytes.
			return nil
		}
		if w.syncing {
			// A flight is in progress. Either it will cover us (its target >= seq, set
			// when it started) or we wake to find syncedSeq still < seq and become the
			// next leader. Wait for the broadcast.
			w.cond.Wait()
			continue
		}
		// No flight running ⇒ we are the leader. Capture the target (all bytes written
		// so far) BEFORE releasing syncMu — batch-then-capture: every writer already
		// blocked here with seq <= target arrived before this capture, so our Sync
		// covers them. Writers arriving after the capture get a later seq > target and
		// fall through to the NEXT flight.
		w.syncing = true
		target := w.writeSeq
		w.syncMu.Unlock()

		if w.beforeSync != nil {
			w.beforeSync() // test seam: park followers behind this in-flight flight.
		}
		err := w.f.Sync() // covers every byte written before `target` was captured.

		w.syncMu.Lock()
		w.syncing = false
		if err != nil {
			// fsyncgate: poison BEFORE returning (and before the broadcast, so every
			// woken waiter observes the latch) — a failed fsync may have dropped its
			// dirty pages, and a follower retrying Sync() could then be acked on bytes
			// that are gone. Fail closed; only a reopen recovers.
			w.poisoned.Store(true)
		} else if target > w.syncedSeq {
			w.syncedSeq = target
		}
		if w.onSync != nil {
			w.onSync()
		}
		w.cond.Broadcast() // wake folded followers (seq <= target) + next-flight leader.
		if err != nil {
			w.syncMu.Unlock()
			return err // our own bytes are not durable; surface the fsync error.
		}
		// Loop: re-check syncedSeq >= seq (now true, since target >= seq).
	}
}

// truncate empties the log (called by Flush once the checkpoint subsumes it).
// Flush holds the caller's opMu across {snapshot + truncate}, so truncate only
// ever runs once every prior op is captured by the checkpoint. truncate's Sync
// therefore makes those ops durable-via-checkpoint; we advance syncedSeq to the
// current writeSeq so any append still in commit-wait (its bytes just truncated
// but its state in the checkpoint) is satisfied — no ack ever precedes a covering
// Sync, and a writer is never left waiting on bytes the rotation removed.
func (w *wal) truncate() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	// A failure at ANY step of a rotation (truncate/seek/sync) leaves the log's
	// durability state unknown, and — like commitWait — a later writer must never
	// be allowed to retry an fsync that could falsely succeed after the kernel
	// dropped a prior failure's dirty pages (fsyncgate). Fail closed on any error.
	//
	// Best-effort fast-fail if the WAL is ALREADY poisoned: skip a pointless
	// rotation of a known-dead log. This is NOT a full barrier — poison is set
	// under syncMu (in commitWait) while this checks under w.mu, so a leader Sync
	// failing between here and truncate's own Sync below can still let one truncate
	// Sync through. That is harmless: a failed truncate Sync itself poisons and
	// never advances syncedSeq, and poisoned waiters hit the poison gate before the
	// syncedSeq check, so no errored write is ever acked. (In practice Flush holds
	// the caller's opMu across snapshot+truncate, so no concurrent writer op runs
	// here at all — see the truncate doc comment above.)
	if w.poisoned.Load() {
		return ErrWALPoisoned
	}
	// Through a second handle: the append handle cannot truncate on Windows (see
	// truncateFile).
	if err := truncateFile(w.f.Name(), 0, true); err != nil {
		w.poisoned.Store(true)
		return err
	}
	if _, err := w.f.Seek(0, io.SeekStart); err != nil {
		w.poisoned.Store(true)
		return err
	}
	if err := w.f.Sync(); err != nil {
		w.poisoned.Store(true)
		return err
	}
	// NOTE: a SUCCESSFUL truncate+Sync does NOT clear a pre-existing poison. A
	// clean rotation only proves this one Sync returned success — on post-4.13
	// Linux that can happen after the kernel already discarded a prior failure's
	// dirty pages, so "truncate succeeded" is not evidence the device is healthy.
	// Poison is therefore cleared ONLY by a fresh reopen (openWAL), which
	// re-establishes a new file handle and a known durability path.
	w.syncMu.Lock()
	if w.writeSeq > w.syncedSeq {
		w.syncedSeq = w.writeSeq
	}
	if w.onSync != nil {
		w.onSync()
	}
	w.cond.Broadcast()
	w.syncMu.Unlock()
	return nil
}

// refuseCheckpoint returns ErrWALPoisoned when w is poisoned, nil otherwise
// (and for a nil w: a collection without a log).
//
// EVERY PATH THAT WRITES A SNAPSHOT OF A LOG-BACKED COLLECTION CALLS IT FIRST,
// under the collection's opMu. Once the log is poisoned, memory may be AHEAD of
// it: a write refused after its in-memory apply (a delete, a replace, an insert
// whose append or fsync failed) is still applied in memory. A snapshot written
// from that state would make the refused write permanent, and the truncate that
// follows would fail only after the snapshot had replaced the good one, so an
// acknowledged old version would be gone for good. Refusing before the snapshot
// leaves the snapshot and the log on disk exactly as they were, and a reopen
// replays the acknowledged state. truncate's own poison check stays as the
// second line.
//
// On its own it cannot cover a GROUP-COMMIT SYNC THAT FAILS AFTER THE CHECK:
// that fsync runs outside opMu (see commitWait). The snapshot itself therefore
// goes through settle, under opMu, which waits for every record already written
// to be synced and refuses if that fails: Collection.Snapshot and its named and
// multi-vector twins take opMu and settle the log, so for a log that syncs
// before acknowledging, a checkpoint, a backup and a cold-tier eviction all
// capture only writes whose records are on disk. An unsynced (WALNoSync) log
// promises no sync, so for it they capture only writes whose records were
// written without error.
func (w *wal) refuseCheckpoint() error {
	if w != nil && w.poisoned.Load() {
		return ErrWALPoisoned
	}
	return nil
}

// refuseWrite returns ErrWALPoisoned when w is poisoned, nil otherwise (and for
// a nil w: a collection without a log).
//
// EVERY MUTATOR OF A LOG-BACKED COLLECTION CALLS IT FIRST, under the lock that
// orders its apply and its append (opMu), BEFORE it applies anything. Applying
// first and failing the append afterwards would leave a refused write visible
// in memory until a restart (a delete that errored, then a retry that reports
// the point missing). A no-op write is refused too: the log is dead, and
// answering a retried delete with "not there" would hide that.
//
// A group-commit fsync that fails after the check (it runs outside opMu) can
// still poison the log between the check and this writer's append; that writer
// applies, its append fails, and it is refused. Its write was never
// acknowledged, and no checkpoint is taken from that state (refuseCheckpoint),
// so a reopen holds the log's state.
func (w *wal) refuseWrite() error { return w.refuseCheckpoint() }

// settle runs before a snapshot is taken from memory, with the collection's
// opMu held so no record can be written meanwhile. It waits until every record
// already written is synced, and returns ErrWALPoisoned when the log was
// poisoned or that sync fails. Once it returns nil, memory holds no write whose
// record is not on disk and none that was refused: a write that applied but has
// not finished its group-commit wait is made durable here, or the snapshot is
// refused. An unsynced (WALNoSync) log promises no sync, so it is only checked
// for poison. A nil w (no log) settles at once.
func (w *wal) settle() error {
	if w == nil {
		return nil
	}
	if w.poisoned.Load() {
		return ErrWALPoisoned
	}
	if w.noSync {
		return nil
	}
	w.syncMu.Lock()
	seq := w.writeSeq
	w.syncMu.Unlock()
	if err := w.commitWait(seq); err != nil {
		if errors.Is(err, ErrWALPoisoned) {
			return err
		}
		return fmt.Errorf("%w: %v", ErrWALPoisoned, err)
	}
	return nil
}

// close closes the underlying file. Idempotent.
func (w *wal) close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.f == nil {
		return nil
	}
	err := w.f.Close()
	w.f = nil
	return err
}

// errUnknownWALRecord is returned by replayFramed when an INTACT (CRC-valid)
// record carries a record tag this binary does not recognize. Unlike a torn tail
// (which is the legitimate durability boundary and is cut off), a
// CRC-valid frame is a committed record: an unknown tag means the WAL was written
// by a NEWER binary (a downgrade) or is corrupt. Failing loud here prevents
// silently truncating replay and discarding the committed records that follow.
var errUnknownWALRecord = errors.New("vector: WAL contains an unrecognized record tag (newer binary or corruption); refusing to truncate replay")

// replayFramed is the family-AGNOSTIC replay core: it reads path and invokes
// apply(recordPayload) for each intact framed record, in order. apply receives
// the opaque record-payload bytes; a per-family decoder (dense's replayRecord, or
// named/MV elsewhere) interprets them and returns an error to halt replay:
//   - errStopReplay (or any apply-returned error wrapping it): a CRC-valid frame
//     whose body cannot be decoded. The frame was written whole, so this is
//     damage, never a torn tail: replay fails with ErrLogDamaged.
//   - errUnknownWALRecord: a CRC-valid frame with an UNRECOGNIZED tag — replay
//     fails loud (the error propagates) so a downgraded/corrupt WAL is not
//     silently truncated, dropping committed records.
//
// When the frames stop parsing before the end of the file (a short header or
// body, a zero or oversized length, a CRC mismatch) at offset end, the bytes
// from end on are either a half-written tail or mid-log damage:
//   - if any later offset holds a complete, CRC-valid frame, records written
//     after the bad bytes exist, so cutting would drop them: ErrLogDamaged, and
//     the file is left untouched;
//   - otherwise they are a torn tail (a crash mid-append, or trailing zeros from
//     a filesystem that extended the file before the data landed). The bytes are
//     saved to <path>.torn-<unixnano>, the log is truncated to end and fsynced,
//     and a warning is logged. Cutting BEFORE openWAL appends matters: appending
//     after a half-written record would make every later record unreplayable.
//
// A missing file replays nothing.
func replayFramed(path string, apply func(rec []byte) error) error {
	f, err := os.Open(path) //nolint:gosec // caller-supplied path
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	defer func() { _ = f.Close() }()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	size := st.Size()
	br := bufio.NewReaderSize(replayReader(f), 1<<16)
	var end int64 // offset of the first byte not yet consumed by a good record
	for end < size {
		var hdr [8]byte
		if _, err := io.ReadFull(br, hdr[:]); err != nil {
			if size-end >= 8 {
				return err // the header fits the stat'd size, so this is a read failure
			}
			break // short header
		}
		plen := binary.BigEndian.Uint32(hdr[0:4])
		crc := binary.BigEndian.Uint32(hdr[4:8])
		if plen == 0 || plen > maxWALRecord || int64(plen) > size-end-8 {
			break // zero, garbage or overlong length
		}
		payload := make([]byte, plen)
		if _, err := io.ReadFull(br, payload); err != nil {
			return err // the length fits the stat'd size, so this is a read failure
		}
		if crc32.ChecksumIEEE(payload) != crc {
			break
		}
		if aerr := apply(payload); aerr != nil {
			if errors.Is(aerr, errStopReplay) {
				return damagedLog(path, end)
			}
			return aerr // unknown tag / unrecoverable -> fail loud
		}
		end += 8 + int64(plen)
	}
	if end >= size {
		return nil
	}
	found, err := laterFrameExists(f, end+1, size)
	if err != nil {
		return err
	}
	if found {
		return damagedLog(path, end)
	}
	return cutTornTail(f, path, end, size)
}

// replayReader wraps the file replayFramed reads records from. Tests replace
// it to make a read fail; production reads the file directly.
var replayReader = func(f *os.File) io.Reader { return f }

// ErrLogDamaged is returned when a write-ahead log cannot be replayed and the
// damage is not a half-written tail: a complete record follows the bad bytes,
// or a record passes its checksum but cannot be decoded. The error names the
// file and the offset, and the log is left as it was. To recover, stop the
// process, keep a copy of the named file, then truncate it at the named offset:
// that keeps every record before the offset and loses the ones after it.
var ErrLogDamaged = errors.New("vector: write-ahead log damaged")

func damagedLog(path string, end int64) error {
	return fmt.Errorf("%w: %s at offset %d", ErrLogDamaged, path, end)
}

// tornScanWindow is how much of the log laterFrameExists reads at a time, so a
// long tail is scanned without loading it into memory.
const tornScanWindow = 1 << 20

// laterFrameExists reports whether any offset in [from, size) starts a complete
// frame: a length in (0, maxWALRecord] that fits in the file and a payload whose
// CRC matches. It reads bounded windows with ReadAt and stops at the first such
// frame. Offsets whose length field is zero are skipped without a CRC, so a long
// run of zeros costs one pass over its bytes.
//
// Candidate payloads overlap, and checksumming each one in full costs up to
// 64 MiB per offset: hours over a tail of a few tens of megabytes whose bytes
// read as plausible lengths. A long payload's CRC is therefore derived from
// running CRCs of the tail (see tailCRC), so each candidate costs at most a few
// kilobytes of checksumming whatever its length, and the answer is the same.
func laterFrameExists(f *os.File, from, size int64) (bool, error) {
	tc := newTailCRC(f, from, size)
	buf := make([]byte, tornScanWindow+8)
	for base := from; base+8 <= size; {
		n := int64(len(buf))
		if size-base < n {
			n = size - base
		}
		win := buf[:n]
		if _, err := f.ReadAt(win, base); err != nil {
			return false, err
		}
		// Every offset whose 8-byte header lies inside win is examined; the
		// window then advances so the next one starts at the first unexamined
		// offset (headers straddling the boundary are re-read there).
		last := n - 8
		for i := int64(0); i <= last; i++ {
			if win[i] == 0 {
				// A frame needs a non-zero length, so skip to three bytes before
				// the next non-zero byte (its length's last byte at the latest).
				nz := i + 1
				for nz < n && win[nz] == 0 {
					nz++
				}
				if nz == n {
					break // the rest of the window is zeros
				}
				if next := nz - 3; next > i {
					i = next - 1
					continue
				}
			}
			plen := int64(binary.BigEndian.Uint32(win[i : i+4]))
			if plen == 0 || plen > maxWALRecord || plen > size-(base+i)-8 {
				continue
			}
			crc := binary.BigEndian.Uint32(win[i+4 : i+8])
			var got uint32
			if i+8+plen <= n && plen <= 2*tailCRCStride {
				got = crc32.ChecksumIEEE(win[i+8 : i+8+plen])
			} else {
				start := base + i + 8
				cs, err := tc.prefix(start)
				if err != nil {
					return false, err
				}
				ce, err := tc.prefix(start + plen)
				if err != nil {
					return false, err
				}
				got = ce ^ crcZeros(cs, plen)
			}
			if got == crc {
				return true, nil
			}
		}
		base += last + 1
	}
	return false, nil
}

// tailCRCStride is how far apart tailCRC keeps its running CRCs: what a
// candidate payload costs to checksum at most, at each end.
const tailCRCStride = 4096

// tailCRC gives the CRC-32 (IEEE) of any prefix [from, pos) of a log tail. It
// keeps the running CRC at every tailCRCStride bytes, computed forward only as
// far as a query needs (at most maxWALRecord past the scan), and finishes a
// query from the nearest one with at most tailCRCStride bytes of work.
//
// CRC-32 is linear: for consecutive byte strings A and B,
// crc(A||B) = crcZeros(crc(A), len(B)) ^ crc(B). So the CRC of the payload
// [a, b) is prefix(b) ^ crcZeros(prefix(a), b-a).
type tailCRC struct {
	f          *os.File
	from, size int64
	cps        []uint32 // cps[k] = crc of [from, from+k*tailCRCStride)
	scratch    []byte
}

func newTailCRC(f *os.File, from, size int64) *tailCRC {
	return &tailCRC{f: f, from: from, size: size, cps: []uint32{0}}
}

// prefix returns the CRC of [from, pos), for from <= pos <= size.
func (t *tailCRC) prefix(pos int64) (uint32, error) {
	k := (pos - t.from) / tailCRCStride
	for int64(len(t.cps)) <= k {
		if err := t.extend(); err != nil {
			return 0, err
		}
	}
	at := t.from + k*tailCRCStride
	b, err := t.read(at, pos-at)
	if err != nil {
		return 0, err
	}
	return crc32.Update(t.cps[k], crc32.IEEETable, b), nil
}

// extend adds the running CRCs of the next tornScanWindow bytes.
func (t *tailCRC) extend() error {
	at := t.from + int64(len(t.cps)-1)*tailCRCStride
	n := min(int64(tornScanWindow), t.size-at)
	n -= n % tailCRCStride
	if n <= 0 {
		return fmt.Errorf("vector: torn-tail scan past the end of the log")
	}
	b, err := t.read(at, n)
	if err != nil {
		return err
	}
	c := t.cps[len(t.cps)-1]
	for off := int64(0); off < n; off += tailCRCStride {
		c = crc32.Update(c, crc32.IEEETable, b[off:off+tailCRCStride])
		t.cps = append(t.cps, c)
	}
	return nil
}

func (t *tailCRC) read(at, n int64) ([]byte, error) {
	if int64(cap(t.scratch)) < n {
		t.scratch = make([]byte, n)
	}
	b := t.scratch[:n]
	if n == 0 {
		return b, nil
	}
	if _, err := t.f.ReadAt(b, at); err != nil {
		return nil, err
	}
	return b, nil
}

// crcZerosOps[k] advances an (unconditioned) CRC-32 register over 2^k zero
// bytes, as a 32x32 GF(2) matrix (one column per input bit).
var crcZerosOps = func() (ops [64][32]uint32) {
	var bit [32]uint32 // one zero bit
	bit[0] = 0xedb88320
	for n := 1; n < 32; n++ {
		bit[n] = 1 << (n - 1)
	}
	two := gf2Square(bit)
	four := gf2Square(two)
	ops[0] = gf2Square(four) // eight bits: one byte
	for k := 1; k < len(ops); k++ {
		ops[k] = gf2Square(ops[k-1])
	}
	return ops
}()

func gf2Times(mat *[32]uint32, vec uint32) uint32 {
	var sum uint32
	for i := 0; vec != 0; i, vec = i+1, vec>>1 {
		if vec&1 != 0 {
			sum ^= mat[i]
		}
	}
	return sum
}

func gf2Square(mat [32]uint32) (sq [32]uint32) {
	for n := range sq {
		sq[n] = gf2Times(&mat, mat[n])
	}
	return sq
}

// crcZeros returns crc advanced over n zero bytes without the pre- and
// post-conditioning, the operator in crc(A||B) = crcZeros(crc(A), len(B)) ^
// crc(B) (zlib's crc32_combine).
func crcZeros(crc uint32, n int64) uint32 {
	for k := 0; n > 0; k, n = k+1, n>>1 {
		if n&1 != 0 {
			crc = gf2Times(&crcZerosOps[k], crc)
		}
	}
	return crc
}

// cutTornTail saves the log's bytes from end on to <path>.torn-<unixnano>
// (fsynced, with its directory), then truncates the log to end and fsyncs it.
func cutTornTail(f *os.File, path string, end, size int64) error {
	tornPath := fmt.Sprintf("%s.torn-%d", path, time.Now().UnixNano())
	if err := saveTornBytes(io.NewSectionReader(f, end, size-end), tornPath); err != nil {
		return fmt.Errorf("vector: save torn log tail %s: %w", tornPath, err)
	}
	if err := syncDir(filepath.Dir(path)); err != nil {
		return fmt.Errorf("vector: save torn log tail %s: %w", tornPath, err)
	}
	if terr := truncateFile(path, end, true); terr != nil {
		return fmt.Errorf("vector: cut torn log tail %s: %w", path, terr)
	}
	slog.Warn("vector: cut a half-written write-ahead log tail",
		"log", path, "offset", end, "bytes", size-end, "saved", tornPath)
	return nil
}

func saveTornBytes(r io.Reader, tornPath string) error {
	out, err := os.OpenFile(tornPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600) //nolint:gosec // derived from the log path
	if err != nil {
		return err
	}
	_, werr := io.Copy(out, r)
	if werr == nil {
		werr = out.Sync()
	}
	if cerr := out.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		// An incomplete copy proves nothing and the log keeps the bytes (it is
		// not cut unless the copy succeeded), so it is removed rather than left
		// to fill a disk that may already be short of space.
		_ = os.Remove(tornPath)
	}
	return werr
}

// errStopReplay is what a per-family decoder returns for a malformed body of a
// KNOWN record tag. The frame passed its CRC, so the record was written whole:
// replayFramed reports it as ErrLogDamaged at that record's offset. An apply func
// returns errUnknownWALRecord instead when the frame is intact but the tag is
// unrecognized (fail loud).
var errStopReplay = errors.New("vector: WAL record body undecodable")

// replayWAL reads path and invokes onInsert/onDelete/onSetPayload for each intact
// DENSE record, in order. It is a thin wrapper over the shared replayFramed core:
// the per-record apply closure runs the dense replayRecord switch over the 3
// dense record types. A malformed body fails the replay with ErrLogDamaged and an
// unknown tag with errUnknownWALRecord; a torn tail is cut by replayFramed. A
// missing file replays nothing.
func replayWAL(
	path string,
	onInsert func(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyExpires map[string]uint64, version uint64),
	onDelete func(id uint64),
	onSetPayload func(id uint64, meta Metadata, keyExpires map[string]uint64, version uint64),
) error {
	return replayFramed(path, func(rec []byte) error {
		return replayRecord(rec, onInsert, onDelete, onSetPayload)
	})
}

// replayRecord decodes one record payload and dispatches it. Returns nil on a
// successfully applied record, errStopReplay on a malformed body of a KNOWN tag
// (damage → ErrLogDamaged), or errUnknownWALRecord on an unrecognized tag (an
// intact frame from a newer/downgraded binary → fail loud, not silent truncation).
func replayRecord(
	payload []byte,
	onInsert func(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyExpires map[string]uint64, version uint64),
	onDelete func(id uint64),
	onSetPayload func(id uint64, meta Metadata, keyExpires map[string]uint64, version uint64),
) error {
	r := bytes.NewReader(payload)
	t, err := r.ReadByte()
	if err != nil {
		return errStopReplay
	}
	switch walRecType(t) {
	case walDelete:
		id, err := readU64(r)
		if err != nil {
			return errStopReplay
		}
		onDelete(id)
		return nil
	case walSetPayload:
		id, err := readU64(r)
		if err != nil {
			return errStopReplay
		}
		meta, ok := readOptMeta(r)
		if !ok {
			return errStopReplay
		}
		ke, ok := readOptKeyExpires(r)
		if !ok {
			return errStopReplay
		}
		version, ok := readOptVersion(r)
		if !ok {
			return errStopReplay
		}
		onSetPayload(id, meta, ke, version)
		return nil
	case walInsert:
		id, err := readU64(r)
		if err != nil {
			return errStopReplay
		}
		ttlMs, err := readU64(r)
		if err != nil {
			return errStopReplay
		}
		dim, err := readU32(r)
		if err != nil || dim > uint32(maxWALRecord/4) {
			return errStopReplay
		}
		vec := make([]float32, dim)
		for i := range vec {
			if vec[i], err = readF32(r); err != nil {
				return errStopReplay
			}
		}
		meta, ok := readOptMeta(r)
		if !ok {
			return errStopReplay
		}
		sparse, ok := readOptSparse(r)
		if !ok {
			return errStopReplay
		}
		version, ok := readOptVersion(r)
		if !ok {
			return errStopReplay
		}
		// Trailing optional per-key-deadline block (absolute unix-millis). An OLD
		// record (no block) reads (nil, true) at EOF — no per-key TTL.
		keyExpires, ok := readOptKeyExpires(r)
		if !ok {
			return errStopReplay
		}
		onInsert(id, vec, time.Duration(ttlMs)*time.Millisecond, meta, sparse, keyExpires, version) //nolint:gosec
		return nil
	default:
		// CRC-valid frame with an unrecognized tag: written by a NEWER binary (a
		// downgrade) or corrupt. Fail loud rather than silently truncating replay
		// and discarding the committed records that follow this one.
		return errUnknownWALRecord
	}
}

func readOptMeta(r io.Reader) (Metadata, bool) {
	var flag [1]byte
	if _, err := io.ReadFull(r, flag[:]); err != nil {
		return nil, false
	}
	if flag[0] == 0 {
		return nil, true
	}
	n, err := readU32(r)
	if err != nil {
		return nil, false
	}
	m := make(Metadata, n)
	for i := uint32(0); i < n; i++ {
		key, err := readString(r)
		if err != nil {
			return nil, false
		}
		val, err := readValue(r)
		if err != nil {
			return nil, false
		}
		m[key] = val
	}
	return m, true
}

// readOptKeyExpires is the inverse of writeOptKeyExpires. It tolerates EOF (an
// OLD walSetPayload record predating the per-key-TTL block) by returning
// (nil, true) — no per-key TTL, replay continues. A torn block (flag present but
// truncated body) returns (nil, false), and replay fails with ErrLogDamaged.
func readOptKeyExpires(r io.Reader) (map[string]uint64, bool) {
	var flag [1]byte
	if _, err := io.ReadFull(r, flag[:]); err != nil {
		return nil, true // EOF: old record without the trailing block — treat as none
	}
	if flag[0] == 0 {
		return nil, true
	}
	n, err := readU32(r)
	if err != nil {
		return nil, false
	}
	ke := make(map[string]uint64, n)
	for i := uint32(0); i < n; i++ {
		key, err := readString(r)
		if err != nil {
			return nil, false
		}
		dl, err := readU64(r)
		if err != nil {
			return nil, false
		}
		ke[key] = dl
	}
	return ke, true
}

func readOptSparse(r io.Reader) (*SparseVector, bool) {
	var flag [1]byte
	if _, err := io.ReadFull(r, flag[:]); err != nil {
		return nil, false
	}
	if flag[0] == 0 {
		return nil, true
	}
	nnz, err := readU32(r)
	if err != nil {
		return nil, false
	}
	sv := &SparseVector{Indices: make([]uint32, nnz), Values: make([]float32, nnz)}
	for i := uint32(0); i < nnz; i++ {
		if sv.Indices[i], err = readU32(r); err != nil {
			return nil, false
		}
		if sv.Values[i], err = readF32(r); err != nil {
			return nil, false
		}
	}
	return sv, true
}
