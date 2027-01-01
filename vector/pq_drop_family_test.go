// SPDX-License-Identifier: Apache-2.0

package vector

import (
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// A PQDropVecs index takes no insert once it has dropped its float vectors. The
// named and multi-vector collections built on it must neither lose a point to a
// write it refuses, nor one they acknowledged to a log replay.

// dropFamily is a named or a multi-vector collection under test.
type dropFamily struct {
	create  func(*CollectionStore) error
	put     func(*CollectionStore, uint64) error
	del     func(*CollectionStore, uint64) error
	flush   func(*CollectionStore) error
	ids     func(*CollectionStore, uint64) map[uint64]bool // those of 1..n with all their vectors
	index   func(*CollectionStore) *hnsw
	logPath func(string) string
}

func dropFamilies(t *testing.T) map[string]dropFamily {
	named := func(cs *CollectionStore) *NamedCollection {
		c, ok := cs.GetNamed("c")
		if !ok {
			t.Fatal("no named collection")
		}
		return c
	}
	multi := func(cs *CollectionStore) *MultiVectorIndex {
		c, ok := cs.GetMultiVector("c")
		if !ok {
			t.Fatal("no multi-vector collection")
		}
		return c
	}
	return map[string]dropFamily{
		"named": {
			create: func(cs *CollectionStore) error {
				drop := NamedVectorParams{Dim: durableTestDim, Metric: Cosine, M: 16, EfConstruction: 64, EfSearch: 32,
					Quant: QuantPQ, PQDropVecs: true, IVFTrainThreshold: 8}
				return cs.CreateNamedConfig("c", NamedConfig{WAL: true, Spaces: map[string]NamedVectorParams{
					"a": drop, "b": {Dim: durableTestDim, Metric: Cosine, M: 16, EfConstruction: 64, EfSearch: 32}}})
			},
			put: func(cs *CollectionStore, id uint64) error {
				return named(cs).Insert(id, map[string][]float32{"a": durableVec(int(id)), "b": durableVec(int(id))}, nil, 0)
			},
			del:   func(cs *CollectionStore, id uint64) error { _, err := named(cs).Delete(id); return err },
			flush: func(cs *CollectionStore) error { return cs.FlushNamed("c") },
			ids: func(cs *CollectionStore, n uint64) map[uint64]bool {
				out := map[uint64]bool{}
				for id := uint64(1); id <= n; id++ {
					if _, _, _, _, ok := named(cs).Get(id); ok {
						// Ask the spaces: the collection's Get also returns a vector that
						// is deleted in its space, which no search finds.
						_, _, _, _, _, a := named(cs).indexes["a"].Get(id)
						_, _, _, _, _, b := named(cs).indexes["b"].Get(id)
						out[id] = a && b
					}
				}
				return out
			},
			index:   func(cs *CollectionStore) *hnsw { return named(cs).indexes["a"].(*hnsw) },
			logPath: func(dir string) string { return familyLog(dir, "nwal") },
		},
		"multi-vector": {
			create: func(cs *CollectionStore) error {
				return cs.CreateMultiVector("c", MultiVectorConfig{Dim: durableTestDim, M: 16, EfConstruction: 64, EfSearch: 32, Seed: 1,
					Quant: QuantPQ, PQDropVecs: true, IVFTrainThreshold: 22, WAL: true})
			},
			put: func(cs *CollectionStore, id uint64) error { // the 8th document reaches 22 tokens part way
				s := int(id) * 3
				return multi(cs).Add(id, [][]float32{durableVec(s), durableVec(s + 1), durableVec(s + 2)}, nil)
			},
			del: func(cs *CollectionStore, id uint64) error {
				if !multi(cs).Delete(id) {
					return errors.New("nothing deleted")
				}
				return nil
			},
			flush: func(cs *CollectionStore) error { return cs.FlushMVWAL("c") },
			ids: func(cs *CollectionStore, n uint64) map[uint64]bool {
				out := map[uint64]bool{}
				for id := uint64(1); id <= n; id++ {
					if tokens, _, _, ok := multi(cs).Get(id); ok {
						out[id] = len(tokens) == 3
					}
				}
				return out
			},
			index:   func(cs *CollectionStore) *hnsw { return multi(cs).idx.(*hnsw) },
			logPath: func(dir string) string { return familyLog(dir, "mvwal") },
		},
	}
}

func openFamily(t *testing.T, dir string) *CollectionStore {
	t.Helper()
	cs, err := OpenCollectionStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cs.Close() })
	return cs
}

func TestDroppedFamiliesKeepPoints(t *testing.T) {
	for name, f := range dropFamilies(t) {
		must := func(t *testing.T, err error) {
			t.Helper()
			if err != nil {
				t.Fatal(err)
			}
		}
		check := func(t *testing.T, cs *CollectionStore, want map[uint64]bool) {
			t.Helper()
			if got := f.ids(cs, 20); !maps.Equal(got, want) {
				t.Errorf("points = %v, want %v", got, want)
			}
			if !f.index(cs).vecsDropped() {
				t.Error("the vectors are not dropped")
			}
		}
		// fill puts 1..8, deleting and putting 2 again on the way: the 8th drops.
		fill := func(t *testing.T, cs *CollectionStore) map[uint64]bool {
			t.Helper()
			must(t, f.create(cs))
			want := map[uint64]bool{}
			for id := uint64(1); id <= 8; id++ {
				must(t, f.put(cs, id))
				want[id] = true
				if id == 4 {
					must(t, f.del(cs, 2))
					f.index(cs).Reclaim()
					must(t, f.put(cs, 2))
				}
			}
			return want
		}

		t.Run(name+"/refused write", func(t *testing.T) {
			cs := openFamily(t, t.TempDir())
			want := fill(t, cs)
			check(t, cs, want)
			for _, id := range []uint64{3, 15} {
				if err := f.put(cs, id); !errors.Is(err, ErrPQDropVecsReadOnly) {
					t.Errorf("put %d: %v, want ErrPQDropVecsReadOnly", id, err)
				}
			}
			check(t, cs, want)
		})
		t.Run(name+"/replay", func(t *testing.T) {
			dir, dead := t.TempDir(), filepath.Join(t.TempDir(), "dead")
			cs := openFamily(t, dir)
			want := fill(t, cs)
			must(t, f.del(cs, 5))
			delete(want, 5)
			copyTree(t, dir, dead)
			check(t, openFamily(t, dead), want)
		})
		t.Run(name+"/replay over the checkpoint", func(t *testing.T) {
			// A stop after the checkpoint is published and before the log is emptied
			// leaves both.
			dir, dead := t.TempDir(), filepath.Join(t.TempDir(), "dead")
			cs := openFamily(t, dir)
			want := fill(t, cs)
			log := filepath.Join(t.TempDir(), "log")
			copyTestFile(t, f.logPath(dir), log)
			must(t, f.flush(cs))
			copyTree(t, dir, dead)
			copyTestFile(t, log, f.logPath(dead))
			check(t, openFamily(t, dead), want)

			// A malformed record (a delete without its id) before the last insert is
			// covered by the checkpoint too, and still reported.
			bad := filepath.Join(t.TempDir(), "bad")
			copyTree(t, dir, bad)
			w, err := openWAL(f.logPath(bad), true)
			must(t, err)
			del := byte(namedDeleteRec)
			if name == "multi-vector" {
				del = byte(mvDeleteRec)
			}
			_, err = w.appendFramedStaged([]byte{del})
			must(t, err)
			must(t, w.close())
			head, err := os.ReadFile(f.logPath(bad))
			must(t, err)
			tail, err := os.ReadFile(log)
			must(t, err)
			must(t, os.WriteFile(f.logPath(bad), append(head, tail...), 0o600))
			if cs, err := OpenCollectionStore(bad); !errors.Is(err, ErrLogDamaged) {
				t.Errorf("open with a malformed record: %v, want ErrLogDamaged", err)
				if err == nil {
					_ = cs.Close()
				}
			}

			if name != "multi-vector" {
				return
			}
			// A marker written before it carried the setting.
			old := filepath.Join(t.TempDir(), "old")
			copyTree(t, dir, old)
			copyTestFile(t, log, f.logPath(old))
			marker := filepath.Join(old, "vectors", DefaultTenant, "c.mvcfg")
			b, err := os.ReadFile(marker)
			must(t, err)
			cut := strings.Replace(string(b), `,"pq_drop_vecs":true`, "", 1)
			if cut == string(b) {
				t.Fatalf("no such setting in %s", b)
			}
			must(t, os.WriteFile(marker, []byte(cut), 0o600))
			check(t, openFamily(t, old), want)
		})
	}
}

func familyLog(dir, ext string) string {
	m, err := filepath.Glob(filepath.Join(dir, "vectors", DefaultTenant, "c*."+ext))
	if err != nil || len(m) != 1 {
		panic(fmt.Sprint("log files: ", m, err))
	}
	return m[0]
}

// TestMultiVectorMarkerKeepsEverySetting: a setting the marker lacks is silently
// reset by a restart.
func TestMultiVectorMarkerKeepsEverySetting(t *testing.T) {
	var cfg MultiVectorConfig
	v := reflect.ValueOf(&cfg).Elem()
	for i := range v.NumField() {
		switch name := v.Type().Field(i).Name; name {
		case "MmapPath", "GraphMmapPath", "SuppressSweep": // set by the store on every open
			continue
		default:
			switch f := v.Field(i); f.Kind() {
			case reflect.Bool:
				f.SetBool(true)
			case reflect.Float64:
				f.SetFloat(1.5)
			default:
				if f.CanUint() {
					f.SetUint(1)
				} else {
					f.SetInt(1)
				}
			}
		}
	}
	path := filepath.Join(t.TempDir(), "c.mvcfg")
	if err := writeMVConfig(path, cfg); err != nil {
		t.Fatal(err)
	}
	got, err := readMVConfig(path)
	if err != nil {
		t.Fatal(err)
	}
	if got != cfg {
		t.Errorf("read back %+v, want %+v", got, cfg)
	}
}
