// SPDX-License-Identifier: Apache-2.0

package vector

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

// TestDurableRestoreDropsSourceMmapPaths: the config in a Persistent collection's
// backup names the source store's mapped files. Restored as a durable collection
// it must not keep them, or the next open truncates the source's files.
func TestDurableRestoreDropsSourceMmapPaths(t *testing.T) {
	srcDir, dstDir := t.TempDir(), t.TempDir()
	src := openDurable(t, srcDir)
	defer func() { _ = src.Close() }()
	if err := src.CreateCollection("mem", durablePersistentCfg()); err != nil {
		t.Fatal(err)
	}
	c, ok := src.Acquire("mem")
	if !ok {
		t.Fatal("no collection")
	}
	want := map[uint64]string{}
	for i := 1; i <= 20; i++ {
		if err := c.Upsert(uint64(i), durableVec(i), "doc", 0, nil, nil); err != nil {
			t.Fatal(err)
		}
		want[uint64(i)] = "doc"
	}
	cfg := c.Config()
	if cfg.MmapPath == "" || cfg.GraphMmapPath == "" {
		t.Fatalf("the source config names no mapped files: %+v", cfg)
	}
	var snap bytes.Buffer
	if err := c.Snapshot(&snap); err != nil {
		t.Fatal(err)
	}
	c.Release()
	if err := src.Flush("mem"); err != nil {
		t.Fatal(err)
	}
	vecs, err := os.ReadFile(cfg.MmapPath)
	if err != nil {
		t.Fatal(err)
	}

	dst := openDurable(t, dstDir, "mem")
	if err := dst.RestoreCollectionWithConfig("mem", cfg, &snap); err != nil {
		t.Fatal(err)
	}
	if m := manifestOf(t, dstDir, "mem"); m.QuantStorage != QuantInRAM || m.MmapPath != "" || m.GraphMmapPath != "" {
		t.Errorf("restored manifest keeps the source's storage: %v %q %q", m.QuantStorage, m.MmapPath, m.GraphMmapPath)
	}
	if err := dst.Close(); err != nil {
		t.Fatal(err)
	}
	dst = openDurable(t, dstDir, "mem")
	defer func() { _ = dst.Close() }()
	assertPoints(t, pointsOf(t, dst, "mem"), want)
	if after, err := os.ReadFile(cfg.MmapPath); err != nil || !bytes.Equal(vecs, after) {
		t.Errorf("reopening the restored collection changed the source's vectors (read err %v)", err)
	}
}

// TestOpenWALSyncsDirectory: a log whose directory entry is not durable can
// vanish on power loss with every write it acknowledged, so a synced log is not
// opened until its directory is synced.
func TestOpenWALSyncsDirectory(t *testing.T) {
	tr := trapSyncDir(t)
	path := filepath.Join(t.TempDir(), "c.wal")
	if w, err := openWAL(path, false); !errors.Is(err, errInjectedDirSync) {
		if err == nil {
			_ = w.close()
		}
		t.Fatalf("openWAL with a failing directory sync: err = %v, want the injected one", err)
	}
	if !tr.sawDirOf(path) {
		t.Error("the log's directory was not synced")
	}
	w, err := openWAL(path, true)
	if err != nil {
		t.Fatalf("an unsynced log needs no directory sync: %v", err)
	}
	_ = w.close()
}

// expireOnReplace runs expire as a replace reaches the index: after the
// collection's own look at the point, before the index judges the write.
type expireOnReplace struct {
	VectorIndex
	expire func()
}

func (e *expireOnReplace) replaceInsert(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyTTLMs map[string]int64, cas CASCond, stamped bool, nowMs uint64) (uint64, map[string]uint64, error) {
	e.expire()
	return e.VectorIndex.replaceInsert(id, vec, ttl, meta, sparse, keyTTLMs, cas, stamped, nowMs)
}

// TestRefusedReplaceAtExpiryKeepsLogUsable: the replaced point's TTL running out
// while a replace is refused is not a lost point, so the log stays usable.
func TestRefusedReplaceAtExpiryKeepsLogUsable(t *testing.T) {
	for _, tc := range []struct {
		name string
		vec  []float32
		cas  CASCond
		want error
	}{
		{"dimension", []float32{1}, CASCond{}, ErrDimMismatch},
		{"version", durableVec(2), CASCond{Has: true, Expected: 99}, ErrVersionConflict},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cs := openDurable(t, t.TempDir(), "mem")
			defer func() { _ = cs.Close() }()
			if err := cs.CreateCollection("mem", durablePersistentCfg()); err != nil {
				t.Fatal(err)
			}
			c, ok := cs.Acquire("mem")
			if !ok {
				t.Fatal("no collection")
			}
			defer c.Release()
			var now atomic.Int64
			now.Store(time.Now().UnixMilli())
			c.SetNowFunc(now.Load)
			if err := c.Upsert(1, durableVec(1), "a", time.Second, nil, nil); err != nil {
				t.Fatal(err)
			}
			if !c.Exists(1) {
				t.Fatal("the point is not live before the replace")
			}
			c.idx = &expireOnReplace{VectorIndex: c.idx, expire: func() { now.Add(2000) }}
			_, err := c.UpsertCASKeyTTL(1, tc.vec, "b", 0, nil, nil, nil, tc.cas)
			if !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
			if c.Exists(1) {
				t.Fatal("the point did not expire during the replace")
			}
			if err := c.Upsert(2, durableVec(3), "c", 0, nil, nil); err != nil {
				t.Errorf("write after a refused replace: %v", err)
			}
		})
	}
}

// TestCreateRemovesMarkerWhenLogOpenFails: the config marker is published, then
// the log's directory sync fails. The failed create must leave no marker, or a
// restart brings the collection back empty.
func TestCreateRemovesMarkerWhenLogOpenFails(t *testing.T) {
	for _, tc := range []struct {
		name   string
		create func(*CollectionStore) error
		marker func(*CollectionStore) string
	}{
		{"dense", func(cs *CollectionStore) error { return cs.CreateCollection("c", walCfg()) },
			func(cs *CollectionStore) string { p, _ := cs.collectionPath("default/c"); return p }},
		{"named", func(cs *CollectionStore) error {
			return cs.CreateNamedConfig("c", NamedConfig{Spaces: namedTestConfig(), WAL: true})
		}, func(cs *CollectionStore) string { p, _, _ := cs.namedPaths("default/c"); return p }},
		{"multi-vector", func(cs *CollectionStore) error { return cs.CreateMultiVector("c", mvWALConfig()) },
			func(cs *CollectionStore) string { p, _, _ := cs.mvPaths("default/c"); return p }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cs, err := OpenCollectionStore(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = cs.Close() }()
			prev, calls := syncDirf, 0
			defer func() { syncDirf = prev }()
			syncDirf = func(dir string) error {
				if calls++; calls > 1 {
					return errInjectedDirSync
				}
				return prev(dir)
			}
			if err := tc.create(cs); !errors.Is(err, errInjectedDirSync) {
				t.Fatalf("create: err = %v, want the injected one", err)
			}
			if fileExists(tc.marker(cs)) {
				t.Error("the failed create left its marker")
			}
		})
	}
}

// TestDurableOpenIgnoresForeignMmapPaths: a listed log-backed collection whose
// manifest already names another store's mapped files does not open them.
func TestDurableOpenIgnoresForeignMmapPaths(t *testing.T) {
	dir, foreign := t.TempDir(), filepath.Join(t.TempDir(), "other.vecs")
	cs := openDurable(t, dir, "mem")
	if err := cs.CreateCollection("mem", durablePersistentCfg()); err != nil {
		t.Fatal(err)
	}
	if err := cs.Close(); err != nil {
		t.Fatal(err)
	}
	want := bytes.Repeat([]byte{7}, 1<<20)
	if err := os.WriteFile(foreign, want, 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := manifestOf(t, dir, "mem")
	cfg.QuantStorage, cfg.MmapPath = QuantMmap, foreign
	cfgPath, _ := cs.collectionPath("default/mem")
	if err := writeConfig(cfgPath, cfg); err != nil {
		t.Fatal(err)
	}
	cs = openDurable(t, dir, "mem")
	defer func() { _ = cs.Close() }()
	if got, err := os.ReadFile(foreign); err != nil || !bytes.Equal(got, want) {
		t.Errorf("the open changed the other store's file (read err %v)", err)
	}
	if m := manifestOf(t, dir, "mem"); m.MmapPath != "" || m.QuantStorage != QuantInRAM {
		t.Errorf("the manifest still names it: %v %q", m.QuantStorage, m.MmapPath)
	}
}

// TestReplayOverDroppedVectorsKeepsPoints: a stop after a checkpoint's snapshot
// but before its log is emptied replays the whole log over that snapshot. Once
// the index has dropped its vectors it takes no insert, so replaying a covered
// delete and refusing the insert after it would lose an acknowledged point.
func TestReplayOverDroppedVectorsKeepsPoints(t *testing.T) {
	for _, drop := range []bool{false, true} {
		t.Run(fmt.Sprintf("drop=%v", drop), func(t *testing.T) {
			dir := t.TempDir()
			cfg := Config{Dim: durableTestDim, Metric: Cosine, M: 16, EfConstruction: 64, EfSearch: 32, Seed: 1,
				Quant: QuantPQ, QuantPQM: 2, PQDropVecs: drop, IVFTrainThreshold: 8}
			cs := openDurable(t, dir, "mem")
			if err := cs.CreateCollection("mem", cfg); err != nil {
				t.Fatal(err)
			}
			c, ok := cs.Acquire("mem")
			if !ok {
				t.Fatal("no collection")
			}
			want := map[uint64]string{}
			add := func(id uint64) {
				t.Helper()
				if err := c.Upsert(id, durableVec(int(id)), "doc", 0, nil, nil); err != nil {
					t.Fatal(err)
				}
				want[id] = "doc"
			}
			add(1)
			if !c.Delete(1) {
				t.Fatal("nothing deleted")
			}
			for id := uint64(1); id <= 8; id++ {
				add(id)
			}
			if got := c.idx.(*hnsw).vecsDropped(); got != drop {
				t.Fatalf("vectors dropped = %v, want %v", got, drop)
			}
			if !c.Delete(5) { // after the last insert
				t.Fatal("nothing deleted")
			}
			delete(want, 5)
			covered, err := os.ReadFile(walPathOf(dir, "mem"))
			if err != nil {
				t.Fatal(err)
			}
			if err := cs.CheckpointDurable(); err != nil {
				t.Fatal(err)
			}
			c.Release()
			if err := cs.Close(); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(walPathOf(dir, "mem"), covered, 0o600); err != nil {
				t.Fatal(err)
			}
			cs = openDurable(t, dir, "mem")
			defer func() { _ = cs.Close() }()
			assertPoints(t, pointsOf(t, cs, "mem"), want)
		})
	}
}

// TestReplayDoesNotDropVectorsEarly: replay counts deleted points the running
// index had already reclaimed, so it can reach the training threshold sooner.
// Dropping the vectors there would refuse the acknowledged inserts that follow.
func TestReplayDoesNotDropVectorsEarly(t *testing.T) {
	dir, crashed := t.TempDir(), filepath.Join(t.TempDir(), "crashed")
	cs := openDurable(t, dir, "mem")
	defer func() { _ = cs.Close() }()
	if err := cs.CreateCollection("mem", Config{Dim: durableTestDim, Metric: Cosine, M: 16, EfConstruction: 64, EfSearch: 32, Seed: 1,
		Quant: QuantPQ, QuantPQM: 2, PQDropVecs: true, IVFTrainThreshold: 8}); err != nil {
		t.Fatal(err)
	}
	c, ok := cs.Acquire("mem")
	if !ok {
		t.Fatal("no collection")
	}
	defer c.Release()
	want := map[uint64]string{}
	for id := uint64(1); id <= 9; id++ {
		if id == 8 {
			if !c.Delete(3) || c.idx.Reclaim() != 1 {
				t.Fatal("nothing deleted and reclaimed")
			}
			delete(want, 3)
		}
		if err := c.Upsert(id, durableVec(int(id)), "doc", 0, nil, nil); err != nil {
			t.Fatal(err)
		}
		want[id] = "doc"
	}
	if !c.idx.(*hnsw).vecsDropped() {
		t.Fatal("the vectors were not dropped: the test proves nothing")
	}
	copyTree(t, dir, crashed)
	cs2 := openDurable(t, crashed, "mem")
	defer func() { _ = cs2.Close() }()
	assertPoints(t, pointsOf(t, cs2, "mem"), want)
	c2, ok := cs2.Acquire("mem")
	if !ok {
		t.Fatal("no collection")
	}
	defer c2.Release()
	if !c2.idx.(*hnsw).vecsDropped() {
		t.Error("the vectors are kept after the replay")
	}
}

// TestReopenKeepsWritablePQDropVecs: a trained PQDropVecs index that still has
// its vectors takes inserts, and must do so after a reopen too.
func TestReopenKeepsWritablePQDropVecs(t *testing.T) {
	cfg := Config{Dim: durableTestDim, Metric: Cosine, M: 16, EfConstruction: 64, EfSearch: 32, Seed: 1,
		Quant: QuantPQ, QuantPQM: 2, PQDropVecs: true, IVFTrainThreshold: 8}
	const n = 40
	for _, tc := range []struct {
		name string
		fill func(*testing.T, *CollectionStore)
	}{
		{"vamana bulk build", func(t *testing.T, cs *CollectionStore) {
			cfg := cfg
			cfg.IndexType = IndexVamana
			if err := cs.CreateCollection("mem", cfg); err != nil {
				t.Fatal(err)
			}
			ids, vecs := make([]uint64, n), make([][]float32, n)
			for i := range ids {
				ids[i], vecs[i] = uint64(i+1), durableVec(i+1)
			}
			if err := cs.StageBulk("mem", ids, vecs); err != nil {
				t.Fatal(err)
			}
			if err := cs.BuildStaged("mem", 1); err != nil {
				t.Fatal(err)
			}
		}},
		{"restore of a snapshot with vectors", func(t *testing.T, cs *CollectionStore) {
			src := cfg
			src.PQDropVecs = false
			c, err := NewCollection("src", src)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = c.Close() }()
			for id := 1; id <= n; id++ {
				if err := c.Upsert(uint64(id), durableVec(id), "doc", 0, nil, nil); err != nil {
					t.Fatal(err)
				}
			}
			var snap bytes.Buffer
			if err := c.Snapshot(&snap); err != nil {
				t.Fatal(err)
			}
			if err := cs.RestoreCollectionWithConfig("mem", cfg, &snap); err != nil {
				t.Fatal(err)
			}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			cs := openDurable(t, dir, "mem")
			tc.fill(t, cs)
			for id := uint64(100); id < 102; id++ { // before and after the reopen
				c, ok := cs.Acquire("mem")
				if !ok {
					t.Fatal("no collection")
				}
				if h := c.idx.(*hnsw); h.pqUntrained() || h.vecsDropped() {
					t.Fatalf("id %d: trained = %v, dropped = %v; want trained with vectors", id, !h.pqUntrained(), h.vecsDropped())
				}
				if err := c.Upsert(id, durableVec(int(id)), "doc", 0, nil, nil); err != nil {
					t.Fatalf("id %d: %v", id, err)
				}
				c.Release()
				if err := cs.Close(); err != nil {
					t.Fatal(err)
				}
				cs = openDurable(t, dir, "mem")
			}
			defer func() { _ = cs.Close() }()
			if got := len(pointsOf(t, cs, "mem")); got != n+2 {
				t.Errorf("%d points after the reopens, want %d", got, n+2)
			}
		})
	}
}
