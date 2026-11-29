package gwob

import (
	"bytes"
	"math"
	"testing"
)

// concavePentagonObj is a five-sided face with one concave (reflex) vertex.
// The outline is clockwise when viewed from +z, so the Newell normal is -z.
//
//	v1 (0,0) -> v2 (0,4) -> v3 (4,4) -> v4 (4,0) -> v5 (2,1) -> v1
//
// Full square area is 16; the triangular notch cut out at the bottom is
// 0.5*4*1 = 2, so the face area is 14. A fan from v1 would cover a region
// containing (2,2), which is outside the face.
var concavePentagonObj = `
o pentagon
v 0 0 0
v 0 4 0
v 4 4 0
v 4 0 0
v 2 1 0

vt 0 0
vt 0 1
vt 1 1
vt 1 0
vt 0.5 0.25

vn 0 0 -1

usemtl mtl-pent

f 1/1/1 2/2/1 3/3/1 4/4/1 5/5/1
`

func parseTestObj(t *testing.T, name, src string) *Obj {
	t.Helper()
	options := ObjParserOptions{LogStats: LogStats, Logger: func(msg string) { t.Logf("%s: %s", name, msg) }}
	o, err := NewObjFromBuf(name, []byte(src), &options)
	if err != nil {
		t.Fatalf("%s: NewObjFromBuf: %v", name, err)
	}
	return o
}

func triArea(o *Obj, a, b, c int) float64 {
	ax, ay, az := o.VertexCoordinates(a)
	bx, by, bz := o.VertexCoordinates(b)
	cx, cy, cz := o.VertexCoordinates(c)
	ux, uy, uz := float64(bx-ax), float64(by-ay), float64(bz-az)
	vx, vy, vz := float64(cx-ax), float64(cy-ay), float64(cz-az)
	nx := uy*vz - uz*vy
	ny := uz*vx - ux*vz
	nz := ux*vy - uy*vx
	return 0.5 * math.Sqrt(nx*nx+ny*ny+nz*nz)
}

func triNormalZ(o *Obj, a, b, c int) float64 {
	ax, ay, _ := o.VertexCoordinates(a)
	bx, by, _ := o.VertexCoordinates(b)
	cx, cy, _ := o.VertexCoordinates(c)
	return float64((bx-ax)*(cy-ay) - (by-ay)*(cx-ax))
}

// pointInTriangleXY reports whether the xy projection of point p lies inside
// triangle abc (boundary counts as inside).
func pointInTriangleXY(o *Obj, p [2]float64, a, b, c int) bool {
	ax, ay, _ := o.VertexCoordinates(a)
	bx, by, _ := o.VertexCoordinates(b)
	cx, cy, _ := o.VertexCoordinates(c)
	apx, apy := p[0]-float64(ax), p[1]-float64(ay)
	bpx, bpy := p[0]-float64(bx), p[1]-float64(by)
	cpx, cpy := p[0]-float64(cx), p[1]-float64(cy)
	d1 := float64(bx-ax)*apy - float64(by-ay)*apx
	d2 := float64(cx-bx)*bpy - float64(cy-by)*bpx
	d3 := float64(ax-cx)*cpy - float64(ay-cy)*cpx
	hasNeg := d1 < -1e-9 || d2 < -1e-9 || d3 < -1e-9
	hasPos := d1 > 1e-9 || d2 > 1e-9 || d3 > 1e-9
	return !(hasNeg && hasPos)
}

func TestConcavePentagonTriangulation(t *testing.T) {
	o := parseTestObj(t, "concavePentagon", concavePentagonObj)

	if len(o.Indices) != 9 {
		t.Fatalf("want 9 indices (3 triangles), got %d: %v", len(o.Indices), o.Indices)
	}

	if len(o.Groups) != 1 {
		t.Fatalf("want 1 group, got %d", len(o.Groups))
	}
	g := o.Groups[0]
	if g.IndexCount != 9 {
		t.Errorf("group index count: want=9 got=%d", g.IndexCount)
	}
	if g.Usemtl != "mtl-pent" {
		t.Errorf("group material: want=mtl-pent got=%s", g.Usemtl)
	}
	if g.Name != "pentagon" {
		t.Errorf("group name: want=pentagon got=%s", g.Name)
	}

	// Every corner keeps its own UV: 5 distinct (u,v) pairs were defined and
	// each vertex corner of the face referenced one of them.
	if !o.TextCoordFound {
		t.Fatal("want texture coordinates to be present")
	}

	area := 0.0
	for i := 0; i < len(o.Indices); i += 3 {
		a, b, c := o.Indices[i], o.Indices[i+1], o.Indices[i+2]
		area += triArea(o, a, b, c)

		// Winding must follow the original (clockwise) outline: every piece
		// has a negative signed area around -z.
		if z := triNormalZ(o, a, b, c); z >= 0 {
			t.Errorf("triangle %d winding: want negative z, got %f", i/3, z)
		}
	}

	const wantArea = 14.0
	if math.Abs(area-wantArea) > 1e-5 {
		t.Errorf("total triangulated area: want=%v got=%v", wantArea, area)
	}

	// The notch must remain a hole: (2,0.5) sits inside the triangular notch
	// and would be covered by an incorrect fan from v1.
	notch := [2]float64{2, 0.5}
	for i := 0; i < len(o.Indices); i += 3 {
		if pointInTriangleXY(o, notch, o.Indices[i], o.Indices[i+1], o.Indices[i+2]) {
			t.Errorf("notch point %v was covered by triangle %v", notch, o.Indices[i:i+3])
		}
	}

	// The outline itself is still fully covered: points lying on the face
	// must belong to some triangle.
	for _, p := range [][2]float64{{1, 0.6}, {3, 0.6}, {2, 2}, {1, 3}, {3, 3}} {
		covered := false
		for i := 0; i < len(o.Indices); i += 3 {
			if pointInTriangleXY(o, p, o.Indices[i], o.Indices[i+1], o.Indices[i+2]) {
				covered = true
				break
			}
		}
		if !covered {
			t.Errorf("face point %v is not covered by any triangle", p)
		}
	}
}

func TestConcavePentagonReverseWinding(t *testing.T) {
	// Same pentagon wound counter-clockwise: the triangulation must follow
	// the reversed outline, keeping positive signed area around +z.
	src := `
o pentagon-ccw
v 0 0 0
v 2 1 0
v 4 0 0
v 4 4 0
v 0 4 0
f 1 2 3 4 5
`
	o := parseTestObj(t, "concavePentagonCCW", src)

	if len(o.Indices) != 9 {
		t.Fatalf("want 9 indices, got %d: %v", len(o.Indices), o.Indices)
	}

	area := 0.0
	for i := 0; i < len(o.Indices); i += 3 {
		a, b, c := o.Indices[i], o.Indices[i+1], o.Indices[i+2]
		area += triArea(o, a, b, c)
		if z := triNormalZ(o, a, b, c); z <= 0 {
			t.Errorf("triangle %d winding: want positive z, got %f", i/3, z)
		}
	}
	if math.Abs(area-14) > 1e-5 {
		t.Errorf("total area: want=14 got=%v", area)
	}
}

func TestConcavePentagonNegativeIndices(t *testing.T) {
	src := `
o pentagon-neg
v 0 0 0
v 0 4 0
v 4 4 0
v 4 0 0
v 2 1 0
f -5 -4 -3 -2 -1
`
	o := parseTestObj(t, "concavePentagonNeg", src)
	if len(o.Indices) != 9 {
		t.Fatalf("want 9 indices, got %d: %v", len(o.Indices), o.Indices)
	}
	area := 0.0
	for i := 0; i < len(o.Indices); i += 3 {
		area += triArea(o, o.Indices[i], o.Indices[i+1], o.Indices[i+2])
	}
	if math.Abs(area-14) > 1e-5 {
		t.Errorf("total area: want=14 got=%v", area)
	}
}

func TestCollinearCornerPolygon(t *testing.T) {
	// Rectangle with an extra vertex in the middle of the bottom edge.
	// The collinear corner must not break triangulation; area stays 4.
	src := `
o collinear
v 0 0 0
v 1 0 0
v 2 0 0
v 2 2 0
v 0 2 0
f 1 2 3 4 5
`
	o := parseTestObj(t, "collinear", src)
	if len(o.Indices) != 9 {
		t.Fatalf("want 9 indices, got %d: %v", len(o.Indices), o.Indices)
	}
	area := 0.0
	for i := 0; i < len(o.Indices); i += 3 {
		area += triArea(o, o.Indices[i], o.Indices[i+1], o.Indices[i+2])
	}
	if math.Abs(area-4) > 1e-5 {
		t.Errorf("total area: want=4 got=%v", area)
	}
}

func TestNonPlanarPolygonFallback(t *testing.T) {
	// v5 is lifted out of the plane; the polygon cannot be triangulated as a
	// planar face, so the deterministic fan fallback is used: 3 triangles.
	src := `
o warped
v 0 0 0
v 0 4 0
v 4 4 0
v 4 0 0
v 2 1 3
f 1 2 3 4 5
`
	o := parseTestObj(t, "warped", src)
	if len(o.Indices) != 9 {
		t.Fatalf("want 9 indices for fan fallback, got %d: %v", len(o.Indices), o.Indices)
	}
	// Fan from v0: triangles (v0,v1,v2),(v0,v2,v3),(v0,v3,v4).
	want := []int{0, 1, 2, 0, 2, 3, 0, 3, 4}
	if !sliceEqualInt(want, o.Indices) {
		t.Errorf("fan fallback indices: want=%v got=%v", want, o.Indices)
	}
}

func TestSelfIntersectingPolygonRejected(t *testing.T) {
	// Pentagram drawn in star order: a non-simple outline. It must not be
	// emitted as a filled fan.
	src := `
o star
v 1 0 0
v 0.309 0.951 0
v -0.809 0.588 0
v -0.809 -0.588 0
v 0.309 -0.951 0
f 1 3 5 2 4
`
	o := parseTestObj(t, "star", src)
	if len(o.Indices) != 0 {
		t.Errorf("self-intersecting face must be rejected, got indices=%v", o.Indices)
	}
}

func TestPolygonWriteReload(t *testing.T) {
	orig := parseTestObj(t, "pentagon-write", concavePentagonObj)

	buf := bytes.Buffer{}
	if err := orig.ToWriter(&buf); err != nil {
		t.Fatalf("ToWriter: %v", err)
	}

	reloaded := parseTestObj(t, "pentagon-reload", buf.String())

	// gwob numbers unified vertices by first appearance, so index values may
	// be renumbered by the round-trip; compare the geometry itself.
	if len(orig.Indices) != len(reloaded.Indices) {
		t.Fatalf("index count after round-trip: want=%d got=%d", len(orig.Indices), len(reloaded.Indices))
	}
	origArea, reloadArea := 0.0, 0.0
	for i := 0; i < len(orig.Indices); i += 3 {
		origArea += triArea(orig, orig.Indices[i], orig.Indices[i+1], orig.Indices[i+2])
		reloadArea += triArea(reloaded, reloaded.Indices[i], reloaded.Indices[i+1], reloaded.Indices[i+2])
	}
	if math.Abs(origArea-reloadArea) > 1e-5 {
		t.Errorf("area after round-trip: want=%v got=%v", origArea, reloadArea)
	}
	if math.Abs(reloadArea-14) > 1e-5 {
		t.Errorf("reloaded area: want=14 got=%v", reloadArea)
	}
	for _, g := range reloaded.Groups {
		if g.Usemtl != "mtl-pent" {
			t.Errorf("material after round-trip: want=mtl-pent got=%s", g.Usemtl)
		}
	}
}

func TestLegacyQuadUnchanged(t *testing.T) {
	// A convex quad keeps the historical v0 v1 v2 / v2 v3 v0 layout.
	src := `
o quad
v 0 0 0
v 0 4 0
v 4 4 0
v 4 0 0
f 1 2 3 4
`
	o := parseTestObj(t, "legacyQuad", src)
	want := []int{0, 1, 2, 2, 3, 0}
	if !sliceEqualInt(want, o.Indices) {
		t.Errorf("legacy quad indices: want=%v got=%v", want, o.Indices)
	}
}
