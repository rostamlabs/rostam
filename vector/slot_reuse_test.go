// SPDX-License-Identifier: Apache-2.0

package vector

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// mappedConfigs are the index types that keep their vectors in a file they
// change in place.
func mappedConfigs(dir string) map[string]Config {
	base := Config{Dim: 16, Metric: Cosine, M: 16, EfConstruction: 100, EfSearch: 64, Seed: 1,
		MmapPath: filepath.Join(dir, "c.vecs")}
	graph := base
	graph.Quant, graph.QuantStorage, graph.GraphMmapPath = QuantSQ8, QuantMmap, filepath.Join(dir, "c.graph")
	vamana := graph
	vamana.Persistent = true
	vamana.IndexType, vamana.VamanaR, vamana.VamanaL, vamana.VamanaAlpha = IndexVamana, 32, 100, 1.2
	ivf := base
	ivf.IndexType, ivf.Persistent, ivf.IVFNlist, ivf.IVFNprobe, ivf.IVFTrainThreshold = IndexIVF, true, 4, 4, 20
	return map[string]Config{"hnsw": graph, "vamana": vamana, "ivf": ivf}
}

func mustInsert(t *testing.T, idx VectorIndex, id uint64, vec []float32) {
	t.Helper()
	if _, _, err := idx.Insert(id, vec, 0, nil, nil, nil, CASCond{}); err != nil {
		t.Fatalf("insert %d: %v", id, err)
	}
}

func mustDelete(t *testing.T, idx VectorIndex, id uint64) {
	t.Helper()
	if ok, err := idx.Delete(id, CASCond{}); err != nil || !ok {
		t.Fatalf("delete %d: %v, %v", id, ok, err)
	}
}

// assertSaved checks that idx holds exactly want, each id with its own vector
// and found by it.
func assertSaved(t *testing.T, idx VectorIndex, want map[uint64][]float32) {
	t.Helper()
	if got := idx.Stats().Size; got != len(want) {
		t.Errorf("%d points, want %d", got, len(want))
	}
	for id, w := range want {
		v, _, _, _, _, ok := idx.Get(id)
		if !ok {
			t.Errorf("id %d is missing", id)
			continue
		}
		for i := range w {
			if math.Abs(float64(v[i]-w[i])) > 1e-5 {
				t.Errorf("id %d holds another vector", id)
				break
			}
		}
		if res, err := idx.Search(w, 1); err != nil || len(res) != 1 || res[0].ID != id {
			t.Errorf("searching for id %d's vector returned %v, %v", id, res, err)
		}
	}
}

// crash copies the files of a running index, as a kill leaves them, and opens
// the copy.
func crash(t *testing.T, name, live string) (VectorIndex, string) {
	t.Helper()
	dead := t.TempDir()
	copyTree(t, live, dead)
	idx, err := openIndex(mappedConfigs(dead)[name], filepath.Join(dead, "c.meta"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = idx.Close() })
	return idx, dead
}

// TestCrashAfterSlotReuseKeepsSavedPoints: the vectors are changed in place, so
// a slot that is reused after the last save no longer holds the vector its
// saved point had. A reopen after a kill must still give every saved id its own.
func TestCrashAfterSlotReuseKeepsSavedPoints(t *testing.T) {
	const n = 60
	for name := range mappedConfigs("") {
		t.Run(name, func(t *testing.T) {
			live := t.TempDir()
			meta := filepath.Join(live, "c.meta")
			idx, err := newIndex(mappedConfigs(live)[name])
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = idx.Close() }()
			vecs := unitVecs(3, 3*n, 16)
			want := map[uint64][]float32{}
			for i := 0; i < n; i++ {
				mustInsert(t, idx, uint64(i+1), vecs[i])
				want[uint64(i+1)] = vecs[i]
			}
			// A slot free at the save belongs to no saved point.
			mustDelete(t, idx, 50)
			idx.Reclaim()
			delete(want, 50)
			if err := idx.SavePersist(meta); err != nil {
				t.Fatal(err)
			}

			mustInsert(t, idx, 500, vecs[n]) // takes the free slot
			mustDelete(t, idx, 7)
			mustDelete(t, idx, 8)
			idx.Reclaim()
			mustInsert(t, idx, 107, vecs[n+1]) // reuses a reclaimed slot
			mustInsert(t, idx, 108, vecs[n+2])
			mustDelete(t, idx, 9)
			mustInsert(t, idx, 9, vecs[n+3]) // the same id again
			if _, _, err := idx.replaceInsert(10, vecs[n+4], 0, nil, nil, nil, CASCond{}, false, 0); err != nil {
				t.Fatal(err)
			}
			if _, _, err := idx.replaceInsert(10, vecs[n+5], 0, nil, nil, nil, CASCond{}, false, 0); err != nil {
				t.Fatal(err)
			}

			again, dead := crash(t, name, live)
			assertSaved(t, again, want)

			// The same, for the index that was just put back: unsaved changes on top
			// of it, and one more kill.
			if _, _, err := again.replaceInsert(11, vecs[n+6], 0, nil, nil, nil, CASCond{}, false, 0); err != nil {
				t.Fatal(err)
			}
			third, _ := crash(t, name, dead)
			assertSaved(t, third, want)
		})
	}
}

// TestSaveAfterSlotReuseKeepsNewVectors: what was kept for an earlier save must
// not undo a later one, even if the later sidecar describes the same points.
func TestSaveAfterSlotReuseKeepsNewVectors(t *testing.T) {
	const n = 20
	for name := range mappedConfigs("") {
		t.Run(name, func(t *testing.T) {
			live := t.TempDir()
			meta := filepath.Join(live, "c.meta")
			idx, err := newIndex(mappedConfigs(live)[name])
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = idx.Close() }()
			vecs := unitVecs(5, 3*n, 16)
			want := map[uint64][]float32{}
			for i := 0; i < n; i++ {
				mustInsert(t, idx, uint64(i+1), vecs[i])
				want[uint64(i+1)] = vecs[i]
			}
			for round := 1; round <= 2; round++ {
				if err := idx.SavePersist(meta); err != nil {
					t.Fatal(err)
				}
				for _, id := range []uint64{3, 4} {
					v := vecs[n*round+int(id)]
					mustDelete(t, idx, id)
					mustInsert(t, idx, id, v)
					want[id] = v
				}
			}
			if err := idx.SavePersist(meta); err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(meta + undoExt); !errors.Is(err, os.ErrNotExist) {
				t.Errorf("the undo file outlives the save: %v", err)
			}
			again, _ := crash(t, name, live)
			assertSaved(t, again, want)
		})
	}
}

// TestBulkBuildOverReclaimedSlots: a bulk build into an emptied mapped index
// takes every slot from zero, so none may stay on the free list, and the points
// of the last save must survive a kill.
func TestBulkBuildOverReclaimedSlots(t *testing.T) {
	const n = 20
	for _, name := range []string{"hnsw", "vamana"} {
		t.Run(name, func(t *testing.T) {
			live := t.TempDir()
			idx, err := newIndex(mappedConfigs(live)[name])
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = idx.Close() }()
			vecs := unitVecs(9, 3*n, 16)
			saved, built := map[uint64][]float32{}, map[uint64][]float32{}
			var ids []uint64
			for i := 0; i < n; i++ {
				mustInsert(t, idx, uint64(i+1), vecs[i])
				saved[uint64(i+1)] = vecs[i]
				ids = append(ids, uint64(i+101))
				built[uint64(i+101)] = vecs[n+i]
			}
			if err := idx.SavePersist(filepath.Join(live, "c.meta")); err != nil {
				t.Fatal(err)
			}
			for i := 0; i < n; i++ {
				mustDelete(t, idx, uint64(i+1))
			}
			idx.Reclaim()
			if err := idx.BuildConcurrent(ids, vecs[n:2*n], 1); err != nil {
				t.Fatal(err)
			}
			mustInsert(t, idx, 999, vecs[2*n])
			built[999] = vecs[2*n]
			assertSaved(t, idx, built)
			again, _ := crash(t, name, live)
			assertSaved(t, again, saved)
		})
	}
}

// TestPersistentStoreSlotReuse is the same crash through the store, and checks
// that dropping the collection leaves no file behind.
func TestPersistentStoreSlotReuse(t *testing.T) {
	dir, dead := t.TempDir(), filepath.Join(t.TempDir(), "dead")
	cs, err := OpenCollectionStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cs.Close() }()
	if err := cs.CreateCollection("c", Config{Dim: 16, Metric: Cosine, M: 16, EfConstruction: 100, EfSearch: 64, Seed: 1,
		Quant: QuantSQ8, Persistent: true}); err != nil {
		t.Fatal(err)
	}
	c, ok := cs.Acquire("c")
	if !ok {
		t.Fatal("no collection")
	}
	vecs := unitVecs(11, 20, 16)
	want := map[uint64][]float32{}
	for i := 0; i < 10; i++ {
		mustInsert(t, c.idx, uint64(i+1), vecs[i])
		want[uint64(i+1)] = vecs[i]
	}
	if err := cs.Flush("c"); err != nil {
		t.Fatal(err)
	}
	if err := c.Upsert(4, vecs[12], "", 0, nil, nil); err != nil {
		t.Fatal(err)
	}
	c.Release()
	copyTree(t, dir, dead)
	cs2, err := OpenCollectionStore(dead)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cs2.Close() }()
	c2, ok := cs2.Acquire("c")
	if !ok {
		t.Fatal("no collection after the kill")
	}
	assertSaved(t, c2.idx, want)
	c2.Release()

	if err := cs.DropCollection("c"); err != nil {
		t.Fatal(err)
	}
	left, err := os.ReadDir(filepath.Join(dir, "vectors", DefaultTenant))
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range left {
		t.Errorf("dropping the collection left %s", e.Name())
	}
}

// TestUndoFileEdges: a torn last record, a sidecar without a save id, and an
// undo file that cannot be written.
func TestUndoFileEdges(t *testing.T) {
	const n = 20
	vecs := unitVecs(13, 2*n, 16)
	start := func(t *testing.T) (string, VectorIndex, map[uint64][]float32) {
		live := t.TempDir()
		idx, err := newIndex(mappedConfigs(live)["hnsw"])
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = idx.Close() })
		want := map[uint64][]float32{}
		for i := 0; i < n; i++ {
			mustInsert(t, idx, uint64(i+1), vecs[i])
			want[uint64(i+1)] = vecs[i]
		}
		if err := idx.SavePersist(filepath.Join(live, "c.meta")); err != nil {
			t.Fatal(err)
		}
		return live, idx, want
	}
	replace := func(idx VectorIndex, id uint64) error {
		_, _, err := idx.replaceInsert(id, vecs[n+int(id)], 0, nil, nil, nil, CASCond{}, false, 0)
		return err
	}

	t.Run("torn record", func(t *testing.T) {
		live, idx, want := start(t)
		if err := replace(idx, 3); err != nil {
			t.Fatal(err)
		}
		f, err := os.OpenFile(filepath.Join(live, "c.meta.undo"), os.O_WRONLY|os.O_APPEND, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.Write(make([]byte, undoRecHead+4*16)); err != nil { // bad checksum
			t.Fatal(err)
		}
		if _, err := f.Write([]byte{5, 0, 0}); err != nil {
			t.Fatal(err)
		}
		_ = f.Close()
		again, _ := crash(t, "hnsw", live)
		assertSaved(t, again, want)
	})

	t.Run("sidecar without a save id", func(t *testing.T) {
		live, idx, want := start(t)
		if err := idx.Close(); err != nil {
			t.Fatal(err)
		}
		meta := filepath.Join(live, "c.meta")
		b, err := os.ReadFile(meta)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(meta, b[:len(b)-len(saveIDMagic)-len(saveID{})], 0o600); err != nil {
			t.Fatal(err)
		}
		old, dir := crash(t, "hnsw", live)
		if err := replace(old, 3); err != nil {
			t.Fatal(err)
		}
		again, _ := crash(t, "hnsw", dir)
		assertSaved(t, again, want)
	})

	t.Run("unwritable", func(t *testing.T) {
		live, idx, want := start(t)
		if err := os.Mkdir(filepath.Join(live, "c.meta.undo"), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := replace(idx, 3); err == nil {
			t.Error("a saved vector was overwritten without being kept")
		}
		assertSaved(t, idx, want)
	})
}

// TestSaveWithFailedDirSyncIsProtected: the renamed sidecar is what an open
// after a kill reads, even if the save then failed.
func TestSaveWithFailedDirSyncIsProtected(t *testing.T) {
	const n = 20
	for name := range mappedConfigs("") {
		t.Run(name, func(t *testing.T) {
			live := t.TempDir()
			idx, err := newIndex(mappedConfigs(live)[name])
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = idx.Close() }()
			vecs := unitVecs(17, 2*n, 16)
			want := map[uint64][]float32{}
			for i := 0; i < n; i++ {
				if i == n/2 {
					if err := idx.SavePersist(filepath.Join(live, "c.meta")); err != nil {
						t.Fatal(err)
					}
				}
				mustInsert(t, idx, uint64(i+1), vecs[i])
				want[uint64(i+1)] = vecs[i]
			}
			sync, injected := syncDirf, errors.New("injected")
			syncDirf = func(string) error { return injected }
			err = idx.SavePersist(filepath.Join(live, "c.meta"))
			syncDirf = sync
			if !errors.Is(err, injected) {
				t.Fatalf("save: %v, want the sync failure", err)
			}
			if _, _, err := idx.replaceInsert(4, vecs[n], 0, nil, nil, nil, CASCond{}, false, 0); err != nil {
				t.Fatal(err)
			}
			again, _ := crash(t, name, live)
			assertSaved(t, again, want)
		})
	}
}

// TestBulkBuildRefusedAfterDrop: an emptied index that dropped its vectors still
// cannot store any. The build used to overwrite the saved vector file, or panic.
func TestBulkBuildRefusedAfterDrop(t *testing.T) {
	live := t.TempDir()
	config := func(dir string) Config {
		cfg := mappedConfigs(dir)["hnsw"]
		cfg.Quant, cfg.QuantPQM, cfg.PQDropVecs, cfg.IVFTrainThreshold = QuantPQ, 4, true, 30
		return cfg
	}
	idx, err := newIndex(config(live))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = idx.Close() }()
	vecs := unitVecs(19, 30, 16)
	want := map[uint64][]float32{}
	for i := 0; i < 30; i++ {
		if i == 20 {
			if err := idx.SavePersist(filepath.Join(live, "c.meta")); err != nil {
				t.Fatal(err)
			}
		}
		mustInsert(t, idx, uint64(i+1), vecs[i])
		if i < 20 {
			want[uint64(i+1)] = vecs[i]
		}
	}
	if !takesNoInsert(idx) {
		t.Fatal("the vectors were not dropped: the test proves nothing")
	}
	for i := 0; i < 30; i++ {
		mustDelete(t, idx, uint64(i+1))
	}
	idx.Reclaim()
	if err := idx.BuildConcurrent([]uint64{100, 101}, vecs[:2], 1); !errors.Is(err, ErrPQDropVecsReadOnly) {
		t.Errorf("build: %v, want ErrPQDropVecsReadOnly", err)
	}
	dead := t.TempDir()
	copyTree(t, live, dead)
	again, err := openIndex(config(dead), filepath.Join(dead, "c.meta"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = again.Close() }()
	assertSaved(t, again, want)
}

// BenchmarkReplaceSaved replaces each saved point of a mapped index once, the
// case that writes to the undo file.
func BenchmarkReplaceSaved(b *testing.B) {
	const n, dim = 5000, 128
	vecs := unitVecs(1, 2*n, dim)
	dir := b.TempDir()
	cfg := mappedConfigs(dir)["hnsw"]
	cfg.Dim = dim
	idx, err := newIndex(cfg)
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = idx.Close() }()
	for i := 0; i < n; i++ {
		if _, _, err := idx.Insert(uint64(i), vecs[i], 0, nil, nil, nil, CASCond{}); err != nil {
			b.Fatal(err)
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if i%n == 0 {
			b.StopTimer()
			if err := idx.SavePersist(filepath.Join(dir, "c.meta")); err != nil {
				b.Fatal(err)
			}
			b.StartTimer()
		}
		if _, _, err := idx.replaceInsert(uint64(i%n), vecs[n+i%n], 0, nil, nil, nil, CASCond{}, false, 0); err != nil {
			b.Fatal(err)
		}
	}
}
