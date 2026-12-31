// SPDX-License-Identifier: Apache-2.0

package vector

import (
	"errors"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func copyTestFile(t *testing.T, src, dst string) {
	t.Helper()
	b, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, b, 0o600); err != nil {
		t.Fatal(err)
	}
}

func unitVecs(seed int64, n, dim int) [][]float32 {
	r := rand.New(rand.NewSource(seed))
	out := make([][]float32, n)
	for i := range out {
		out[i] = make([]float32, dim)
		for j := range out[i] {
			out[i][j] = r.Float32() - 0.5
		}
		normalize(out[i])
	}
	return out
}

// TestPersistOpenAfterUncleanStop reopens a persistent index whose process died
// after inserting past its last SavePersist. The sidecar still describes the
// old slots, but the mapped graph already links to the newer ones, which used
// to panic the first insert or search that walked such a link.
func TestPersistOpenAfterUncleanStop(t *testing.T) {
	const saved, later, dim = 220, 45, 32
	for _, tc := range []struct {
		name string
		set  func(*Config)
	}{
		{"hnsw", func(*Config) {}},
		{"vamana", func(c *Config) { c.IndexType = IndexVamana; c.VamanaR = 32; c.VamanaL = 100; c.VamanaAlpha = 1.2 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			live, dead := t.TempDir(), t.TempDir()
			cfg := Config{
				Dim: dim, Metric: Cosine, M: 16, EfConstruction: 200, EfSearch: 64, Seed: 1,
				Quant: QuantSQ8, QuantStorage: QuantMmap,
				MmapPath:      filepath.Join(live, "vecs"),
				GraphMmapPath: filepath.Join(live, "graph"),
			}
			tc.set(&cfg)
			idx, err := newIndex(cfg)
			if err != nil {
				t.Fatal(err)
			}
			h := idx.(*hnsw)
			defer func() { _ = h.Close() }()
			vecs := unitVecs(7, saved+later, dim)
			insert := func(h *hnsw, from, to int) {
				t.Helper()
				for i := from; i < to; i++ {
					if _, _, err := h.Insert(uint64(i+1), vecs[i], 0, nil, nil, nil, CASCond{}); err != nil {
						t.Fatalf("insert %d: %v", i, err)
					}
				}
			}
			insert(h, 0, saved)
			if _, err := h.Delete(5, CASCond{}); err != nil {
				t.Fatal(err)
			}
			if err := h.SavePersist(filepath.Join(live, "meta")); err != nil {
				t.Fatal(err)
			}
			insert(h, saved, saved+later)

			// What a kill leaves: the old sidecar beside the current mapped files.
			for _, f := range []string{"vecs", "graph", "meta"} {
				copyTestFile(t, filepath.Join(live, f), filepath.Join(dead, f))
			}
			cfg.MmapPath, cfg.GraphMmapPath = filepath.Join(dead, "vecs"), filepath.Join(dead, "graph")
			h2, err := openPersist(cfg, filepath.Join(dead, "meta"))
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = h2.Close() }()

			for _, nd := range h2.nodes {
				for lc := 0; lc <= nd.level; lc++ {
					for _, e := range h2.nbrsAt(nd, lc) {
						if int(e) >= saved {
							t.Fatalf("slot %d level %d links to missing slot %d", nd.slot, lc, e)
						}
					}
				}
			}
			for i := 0; i < saved; i++ {
				res, err := h2.Search(vecs[i], 1)
				if err != nil {
					t.Fatal(err)
				}
				found := len(res) == 1 && res[0].ID == uint64(i+1)
				if deleted := i+1 == 5; found == deleted {
					t.Errorf("id %d: found = %v, deleted = %v", i+1, found, deleted)
				}
			}
			insert(h2, saved, saved+later)
		})
	}
}

// TestInsertPanicWhileLinkingLeavesNoPoint: an insert whose link phase panics
// is reported as failed, so it must not leave its point behind.
func TestInsertPanicWhileLinkingLeavesNoPoint(t *testing.T) {
	const n, dim = 100, 16
	vecs := unitVecs(3, n+1, dim)
	h, err := newHNSW(Config{Dim: dim, Metric: Cosine, M: 8, EfConstruction: 100, EfSearch: 64, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	for i := 0; i < n; i++ {
		if _, _, err := h.Insert(uint64(i+1), vecs[i], 0, nil, nil, nil, CASCond{}); err != nil {
			t.Fatal(err)
		}
	}

	// Damage one link of the entry point, which every traversal expands.
	ep := h.nodes[h.entryPoint]
	good := h.nbrsAt(ep, 0)[0]
	h.nbrsAt(ep, 0)[0] = 1 << 20
	for _, tc := range []struct {
		name   string
		insert func() error
	}{
		{"insert", func() error {
			_, _, err := h.Insert(n+1, vecs[n], 0, nil, nil, nil, CASCond{})
			return err
		}},
		{"restore", func() error { return h.RestoreInsert(n+1, vecs[n], 0, nil, nil, nil, 7) }},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatalf("%s over a damaged link did not panic", tc.name)
				}
			}()
			_ = tc.insert()
		}()
		if _, _, _, _, _, ok := h.Get(n + 1); ok {
			t.Errorf("%s: the failed insert left its point", tc.name)
		}
		if got := h.Stats().Size; got != n {
			t.Errorf("%s: size = %d, want %d", tc.name, got, n)
		}
	}
	h.nbrsAt(ep, 0)[0] = good

	if _, _, err := h.Insert(n+1, vecs[n], 0, nil, nil, nil, CASCond{}); err != nil {
		t.Fatalf("retry: %v", err)
	}
	res, err := h.Search(vecs[n], 1)
	if err != nil || len(res) != 1 || res[0].ID != n+1 {
		t.Fatalf("retry is not searchable: %v %v", res, err)
	}
}

// TestPersistOpenLinksToFreeSlot: a slot the sidecar lists as free, reused after
// the save, is linked to by the mapped graph. Its id in the sidecar is the
// deleted one's, which a search must not return.
func TestPersistOpenLinksToFreeSlot(t *testing.T) {
	const n, dim = 200, 32
	live, dead := t.TempDir(), t.TempDir()
	cfg := Config{
		Dim: dim, Metric: Cosine, M: 8, EfConstruction: 200, EfSearch: 64, Seed: 1,
		Quant: QuantSQ8, QuantStorage: QuantMmap,
		MmapPath: filepath.Join(live, "vecs"), GraphMmapPath: filepath.Join(live, "graph"),
	}
	vecs := unitVecs(11, n+1, dim)
	h, err := newHNSW(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	for i := 0; i < n; i++ {
		if _, _, err := h.Insert(uint64(i+1), vecs[i], 0, nil, nil, nil, CASCond{}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := h.Delete(5, CASCond{}); err != nil {
		t.Fatal(err)
	}
	h.Reclaim()
	if h.graphPastSidecar() {
		t.Fatal("a reclaimed graph still links to the freed slot")
	}
	if err := h.SavePersist(filepath.Join(live, "meta")); err != nil {
		t.Fatal(err)
	}
	if _, _, err := h.Insert(999, vecs[n], 0, nil, nil, nil, CASCond{}); err != nil {
		t.Fatal(err)
	}
	reopen := func() *hnsw {
		t.Helper()
		c := cfg
		c.MmapPath, c.GraphMmapPath = filepath.Join(dead, "vecs"), filepath.Join(dead, "graph")
		h2, err := openPersist(c, filepath.Join(dead, "meta"))
		if err != nil {
			t.Fatal(err)
		}
		return h2
	}
	for _, f := range []string{"vecs", "graph", "meta"} {
		copyTestFile(t, filepath.Join(live, f), filepath.Join(dead, f))
	}
	h2 := reopen()
	res, err := h2.Search(vecs[n], n)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range res {
		if r.ID == 5 {
			t.Error("search returned the deleted id 5")
		}
	}
	edges := func(h *hnsw) (out [][]uint32) {
		for _, nd := range h.nodes {
			if nd == nil {
				continue
			}
			for lc := 0; lc <= nd.level; lc++ {
				out = append(out, append([]uint32(nil), h.nbrsAt(nd, lc)...))
			}
		}
		return out
	}
	want := edges(h2)
	// The rebuilt graph must itself survive a stop without a save.
	if err := h2.Close(); err != nil {
		t.Fatal(err)
	}
	h3 := reopen()
	defer func() { _ = h3.Close() }()
	if !reflect.DeepEqual(edges(h3), want) {
		t.Error("the rebuilt graph was not saved with its sidecar")
	}
}

// TestAutoTrainInsertPanicLeavesNoPoint covers the insert that trips training,
// which links inside the placement section.
func TestAutoTrainInsertPanicLeavesNoPoint(t *testing.T) {
	const n, dim = 100, 16
	vecs := unitVecs(3, n+1, dim)
	h, err := newHNSW(Config{Dim: dim, Metric: Cosine, M: 8, EfConstruction: 100, EfSearch: 64, Seed: 1,
		Quant: QuantSQ, IVFTrainThreshold: n + 1})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	for i := 0; i < n; i++ {
		if _, _, err := h.Insert(uint64(i+1), vecs[i], 0, nil, nil, nil, CASCond{}); err != nil {
			t.Fatal(err)
		}
	}
	h.nbrsAt(h.nodes[h.entryPoint], 0)[0] = 1 << 20
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("insert over a damaged link did not panic")
			}
		}()
		_, _, _ = h.Insert(n+1, vecs[n], 0, nil, nil, nil, CASCond{})
	}()
	if got := h.Stats().Size; got != n {
		t.Errorf("size = %d, want %d", got, n)
	}
}

// TestDurableReplacePanicKeepsOldPoint: a replace that panics has already freed
// the old point in memory. The log must refuse to go on, so that no checkpoint
// makes that permanent and a reopen brings the old point back.
func TestDurableReplacePanicKeepsOldPoint(t *testing.T) {
	dir := t.TempDir()
	cs := openDurable(t, dir, "mem")
	if err := cs.CreateCollection("mem", durablePersistentCfg()); err != nil {
		t.Fatal(err)
	}
	c, ok := cs.Acquire("mem")
	if !ok {
		t.Fatal("no collection")
	}
	for i := 1; i <= 20; i++ {
		if err := c.Upsert(uint64(i), durableVec(i), "old", 0, nil, nil); err != nil {
			t.Fatal(err)
		}
	}
	h := c.idx.(*hnsw)
	id := uint64(7)
	if slot, _ := h.arena.Slot(id); slot == h.entryPoint {
		id = 8
	}
	h.nbrsAt(h.nodes[h.entryPoint], 0)[0] = 1 << 20
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("replace over a damaged link did not panic")
			}
		}()
		_ = c.Upsert(id, durableVec(50), "new", 0, nil, nil)
	}()
	if err := c.Upsert(100, durableVec(3), "x", 0, nil, nil); !errors.Is(err, ErrWALPoisoned) {
		t.Errorf("write after a panicked replace: err = %v, want ErrWALPoisoned", err)
	}
	c.Release()
	if err := cs.CheckpointDurable(); !errors.Is(err, ErrWALPoisoned) {
		t.Errorf("checkpoint after a panicked replace: err = %v, want ErrWALPoisoned", err)
	}
	_ = cs.Close()

	cs = openDurable(t, dir, "mem")
	defer func() { _ = cs.Close() }()
	if got := pointsOf(t, cs, "mem"); got[id] != "old" || len(got) != 20 {
		t.Errorf("after reopen: %d points, id %d = %q; want 20, \"old\"", len(got), id, got[id])
	}
}

// TestPersistOpenRebuildInterrupted: a rebuild rewrites the mapped level-0 rows,
// so a stop before its save must leave a sidecar that makes the next open
// rebuild again, not one whose old list lengths are read over the new rows.
func TestPersistOpenRebuildInterrupted(t *testing.T) {
	const saved, later, dim = 200, 40, 32
	live, dead := t.TempDir(), t.TempDir()
	cfg := Config{
		Dim: dim, Metric: Cosine, M: 8, EfConstruction: 200, EfSearch: 64, Seed: 1,
		Quant: QuantSQ8, QuantStorage: QuantMmap,
		MmapPath: filepath.Join(live, "vecs"), GraphMmapPath: filepath.Join(live, "graph"),
	}
	vecs := unitVecs(11, saved+later, dim)
	h, err := newHNSW(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	for i := range vecs {
		if i == saved {
			if err := h.SavePersist(filepath.Join(live, "meta")); err != nil {
				t.Fatal(err)
			}
		}
		if _, _, err := h.Insert(uint64(i+1), vecs[i], 0, nil, nil, nil, CASCond{}); err != nil {
			t.Fatal(err)
		}
	}
	for _, f := range []string{"vecs", "graph", "meta"} {
		copyTestFile(t, filepath.Join(live, f), filepath.Join(dead, f))
	}
	cfg.MmapPath, cfg.GraphMmapPath = filepath.Join(dead, "vecs"), filepath.Join(dead, "graph")
	meta, metaMid := filepath.Join(dead, "meta"), filepath.Join(dead, "meta.mid")
	prev := syncDirf
	defer func() { syncDirf = prev }()

	// A rebuild that cannot record itself must not touch the rows.
	before, err := os.ReadFile(cfg.GraphMmapPath)
	if err != nil {
		t.Fatal(err)
	}
	syncDirf = func(string) error { return errInjectedDirSync }
	if h2, err := openPersist(cfg, meta); !errors.Is(err, errInjectedDirSync) {
		if err == nil {
			_ = h2.Close()
		}
		t.Fatalf("open with a failing first save: err = %v, want the injected one", err)
	}
	if after, err := os.ReadFile(cfg.GraphMmapPath); err != nil || !reflect.DeepEqual(before, after) {
		t.Fatalf("the rows changed although the rebuild was not recorded (read err %v)", err)
	}

	// A stop after the rows were rewritten, before the final save: the sidecar of
	// the first save beside the rebuilt graph.
	syncDirf = func(dir string) error {
		if !fileExists(metaMid) {
			copyTestFile(t, meta, metaMid)
		}
		return prev(dir)
	}
	h2, err := openPersist(cfg, meta)
	if err != nil {
		t.Fatal(err)
	}
	if err := h2.Close(); err != nil {
		t.Fatal(err)
	}
	syncDirf = prev
	copyTestFile(t, metaMid, meta)

	h3, err := openPersist(cfg, meta)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h3.Close() }()
	for i := 0; i < saved; i++ {
		res, err := h3.Search(vecs[i], 1)
		if err != nil {
			t.Fatal(err)
		}
		if len(res) != 1 || res[0].ID != uint64(i+1) {
			t.Errorf("id %d is not found after an interrupted rebuild: %v", i+1, res)
		}
	}
	for id := uint64(saved + 1); id <= saved+later; id++ {
		if h3.Exists(id) {
			t.Errorf("id %d, added after the last save, is served without its sidecar entry", id)
		}
	}
	if got := h3.Stats().Size; got != saved {
		t.Errorf("size = %d, want the %d saved points", got, saved)
	}
}

// TestFailedLinkIsNotElected: a node whose link phase panicked is not part of
// the graph, so no later election may make it the entry point.
func TestFailedLinkIsNotElected(t *testing.T) {
	const n, dim = 100, 16
	vecs := unitVecs(3, n+1, dim)
	for _, tc := range []struct {
		name string
		set  func(*Config)
	}{
		{"insert", func(*Config) {}},
		{"auto-train", func(c *Config) { c.Quant = QuantSQ; c.IVFTrainThreshold = n + 1 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{Dim: dim, Metric: Cosine, M: 8, EfConstruction: 100, EfSearch: 64, Seed: 1}
			tc.set(&cfg)
			h, err := newHNSW(cfg)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = h.Close() }()
			for i := 0; i < n; i++ {
				if _, _, err := h.Insert(uint64(i+1), vecs[i], 0, nil, nil, nil, CASCond{}); err != nil {
					t.Fatal(err)
				}
			}
			ep, top := h.nodes[h.entryPoint], h.maxLevel
			good := h.nbrsAt(ep, 0)[0]
			h.nbrsAt(ep, 0)[0] = 1 << 20
			h.mL = 1000 // the failed node gets the highest level, which an election prefers
			func() {
				defer func() {
					if recover() == nil {
						t.Fatal("insert over a damaged link did not panic")
					}
				}()
				_, _, _ = h.Insert(n+1, vecs[n], 0, nil, nil, nil, CASCond{})
			}()
			h.nbrsAt(ep, 0)[0] = good
			slot, _ := h.arena.Slot(n + 1)
			if h.nodes[slot].level <= top {
				t.Fatalf("the failed node has level %d, not above %d: the test proves nothing", h.nodes[slot].level, top)
			}
			h.electEntryPoint()
			if h.entryPoint == slot {
				t.Error("the failed node was elected entry point")
			}
		})
	}
}

// TestDurableReplaceFailsAfterPlacing: a replace that fails once the new point is
// in place has already freed the old one. Neither may be served, and the log must
// refuse to go on, so that a reopen brings the old point back.
func TestDurableReplaceFailsAfterPlacing(t *testing.T) {
	for _, tc := range []struct {
		name    string
		set     func(*Config)
		breakIt func(VectorIndex)
	}{
		{"hnsw training error", func(c *Config) { c.Quant = QuantPQ; c.QuantPQM = 4 }, func(ix VectorIndex) {
			h := ix.(*hnsw)
			h.cfg.QuantPQM = 5 // does not divide the dimension
			h.cfg.IVFTrainThreshold = 2
		}},
		{"ivf assignment panic", func(c *Config) {
			c.IndexType, c.Quant, c.RescoreFactor, c.FullText = IndexIVF, QuantNone, 0, nil
			c.IVFNlist, c.IVFTrainThreshold = 2, 10
		}, func(ix VectorIndex) { ix.(*ivf).lists = nil }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			cs := openDurable(t, dir, "mem")
			cfg := durablePersistentCfg()
			tc.set(&cfg)
			if err := cs.CreateCollection("mem", cfg); err != nil {
				t.Fatal(err)
			}
			c, ok := cs.Acquire("mem")
			if !ok {
				t.Fatal("no collection")
			}
			for i := 1; i <= 20; i++ {
				if err := c.Upsert(uint64(i), durableVec(i), "old", 0, nil, nil); err != nil {
					t.Fatal(err)
				}
			}
			tc.breakIt(c.idx)
			failed := false
			func() {
				defer func() { failed = recover() != nil || failed }()
				failed = c.Upsert(7, durableVec(50), "new", 0, nil, nil) != nil
			}()
			if !failed {
				t.Fatal("the replace did not fail")
			}
			if c.Exists(7) {
				t.Error("the failed replace is served")
			}
			if err := c.Upsert(100, durableVec(3), "x", 0, nil, nil); !errors.Is(err, ErrWALPoisoned) {
				t.Errorf("write after the failed replace: err = %v, want ErrWALPoisoned", err)
			}
			c.Release()
			_ = cs.Close()

			cs = openDurable(t, dir, "mem")
			defer func() { _ = cs.Close() }()
			if got := pointsOf(t, cs, "mem"); got[7] != "old" || len(got) != 20 {
				t.Errorf("after reopen: %d points, id 7 = %q; want 20, \"old\"", len(got), got[7])
			}
		})
	}
}

// TestInsertPanicBeforeGraphCoversSlot: a panic between taking a new arena slot
// and placing its node leaves no point either, and Reclaim can free the slot.
func TestInsertPanicBeforeGraphCoversSlot(t *testing.T) {
	const n, dim = 20, 16
	vecs := unitVecs(3, n+1, dim)
	h, err := newHNSW(Config{Dim: dim, Metric: Cosine, M: 8, EfConstruction: 100, EfSearch: 64, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	for i := 0; i < n; i++ {
		if _, _, err := h.Insert(uint64(i+1), vecs[i], 0, nil, nil, nil, CASCond{}); err != nil {
			t.Fatal(err)
		}
	}
	sparse := &SparseVector{Indices: []uint32{1}, Values: []float32{1}}
	good := h.sparseIdx
	h.sparseIdx = nil
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("the insert did not panic")
			}
		}()
		_, _, _ = h.Insert(n+1, vecs[n], 0, nil, sparse, nil, CASCond{})
	}()
	h.sparseIdx = good
	if h.Exists(n+1) || h.Stats().Size != n {
		t.Errorf("the failed insert left its point: size = %d, want %d", h.Stats().Size, n)
	}
	if len(h.level0) < h.arena.Capacity()*h.m0 {
		t.Errorf("the graph holds %d edges for %d slots of %d: a save would not reopen", len(h.level0), h.arena.Capacity(), h.m0)
	}
	if got := h.Reclaim(); got != 1 {
		t.Errorf("reclaimed %d slots, want 1", got)
	}
	if want := estimateInsertBytes(dim, h.cfg.M) * n; h.bytesUsed != want {
		t.Errorf("bytes used = %d after the failed insert was reclaimed, want %d", h.bytesUsed, want)
	}
	if _, _, err := h.Insert(n+1, vecs[n], 0, nil, sparse, nil, CASCond{}); err != nil {
		t.Fatalf("retry: %v", err)
	}
}
