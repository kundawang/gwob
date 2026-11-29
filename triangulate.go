package gwob

import "math"

// faceCorner is a resolved OBJ face corner.
// unified is the index into the unified vertex stream (o.Indices space),
// vi is the source vertex index into objParser.vertCoord (position data).
type faceCorner struct {
	unified int
	vi      int
}

type vec2 struct {
	x, y float64
}

type vec3 struct {
	x, y, z float64
}

func sub3(a, b vec3) vec3           { return vec3{a.x - b.x, a.y - b.y, a.z - b.z} }
func cross3(a, b vec3) vec3         { return vec3{a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x} }
func dot3(a, b vec3) float64        { return a.x*b.x + a.y*b.y + a.z*b.z }
func length3(a vec3) float64        { return math.Sqrt(a.x*a.x + a.y*a.y + a.z*a.z) }
func scale3(a vec3, s float64) vec3 { return vec3{a.x * s, a.y * s, a.z * s} }

func vertCoordAt(vertCoord []float32, vi int) (vec3, bool) {
	off := vi * 3
	if vi < 0 || off+2 >= len(vertCoord) {
		return vec3{}, false
	}
	return vec3{float64(vertCoord[off]), float64(vertCoord[off+1]), float64(vertCoord[off+2])}, true
}

const (
	epsArea = 1e-12 // relative area threshold for degenerate projections
	epsWeld = 1e-9  // relative distance threshold for coincident points
)

// quadNeedsEarClip reports whether a quadrilateral outline cannot use the
// historical split and must be ear-clipped instead. Convex (and collinear)
// quads keep the legacy v0v1v2/v2v3v0 split; a reflex corner does not.
func quadNeedsEarClip(corners []faceCorner, vertCoord []float32) bool {
	if len(corners) != 4 {
		return true
	}
	pts := make([]vec3, 4)
	for i, c := range corners {
		p, ok := vertCoordAt(vertCoord, c.vi)
		if !ok {
			return true
		}
		pts[i] = p
	}
	normal := vec3{}
	for i := 0; i < 4; i++ {
		a, b := pts[i], pts[(i+1)%4]
		normal.x += (a.y - b.y) * (a.z + b.z)
		normal.y += (a.z - b.z) * (a.x + b.x)
		normal.z += (a.x - b.x) * (a.y + b.y)
	}
	if length3(normal) == 0 {
		return true
	}
	for i := 0; i < 4; i++ {
		prev := pts[(i+3)%4]
		cur := pts[i]
		next := pts[(i+1)%4]
		turn := cross3(sub3(cur, prev), sub3(next, cur))
		if dot3(turn, normal) < 0 {
			return true // reflex corner
		}
	}
	return false
}

// triangulatePolygon triangulates a simple planar polygon given in OBJ order.
// It returns the triangle corners (three per triangle, same ordering direction
// as the input polygon), or ok=false when the outline is not a simple,
// (nearly) planar polygon that ear clipping can handle. The caller then falls
// back to the legacy fan/quad behavior.
func triangulatePolygon(corners []faceCorner, vertCoord []float32) ([]faceCorner, bool) {
	n := len(corners)
	if n < 3 {
		return nil, false
	}
	if n == 3 {
		return append([]faceCorner(nil), corners...), true
	}

	pts := make([]vec3, n)
	for i, c := range corners {
		p, ok := vertCoordAt(vertCoord, c.vi)
		if !ok {
			return nil, false
		}
		pts[i] = p
	}

	// Reject duplicate consecutive positions: they make orientation and ear
	// tests ambiguous. Collinear corners are kept, ear clipping skips them.
	scale := 0.0
	for _, p := range pts {
		scale = math.Max(scale, math.Abs(p.x)+math.Abs(p.y)+math.Abs(p.z))
	}
	weld := epsWeld * math.Max(1, scale)
	for i := 0; i < n; i++ {
		if length3(sub3(pts[i], pts[(i+1)%n])) <= weld {
			return nil, false
		}
	}

	// Newell normal: robust for concave polygons and also yields the polygon
	// area (half the normal length).
	normal := vec3{}
	for i := 0; i < n; i++ {
		a, b := pts[i], pts[(i+1)%n]
		normal.x += (a.y - b.y) * (a.z + b.z)
		normal.y += (a.z - b.z) * (a.x + b.x)
		normal.z += (a.x - b.x) * (a.y + b.y)
	}
	normalLen := length3(normal)
	if normalLen == 0 {
		return nil, false // fully degenerate face
	}

	basisScale := 0.0
	for _, p := range pts {
		basisScale = math.Max(basisScale, length3(p))
	}
	basisScale = math.Max(1, basisScale)

	// Reject polygons that are visibly non-planar: max distance from the
	// centroid plane must stay within a small fraction of the face extent.
	plane := scale3(normal, 1/normalLen)
	centroid := vec3{}
	for _, p := range pts {
		centroid.x += p.x / float64(n)
		centroid.y += p.y / float64(n)
		centroid.z += p.z / float64(n)
	}
	extent, maxDev := 0.0, 0.0
	for _, p := range pts {
		rel := sub3(p, centroid)
		extent = math.Max(extent, length3(rel))
		maxDev = math.Max(maxDev, math.Abs(dot3(plane, rel)))
	}
	if extent > 0 && maxDev > 1e-4*extent {
		return nil, false
	}

	// Project to 2D with an orthonormal basis in the polygon plane.
	axis := vec3{1, 0, 0}
	if math.Abs(plane.x) > 0.9 {
		axis = vec3{0, 1, 0}
	}
	u := cross3(plane, axis)
	uLen := length3(u)
	if uLen == 0 {
		return nil, false
	}
	u = scale3(u, 1/uLen)
	v := cross3(plane, u)

	proj := make([]vec2, n)
	for i, p := range pts {
		rel := sub3(p, centroid)
		proj[i] = vec2{dot3(rel, u), dot3(rel, v)}
	}

	// Orientation of the projected outline. The basis (u,v) is right-handed
	// with respect to the Newell normal, so the signed area is normally
	// positive; mirrored/degenerate bases are handled by the sign.
	signedArea := 0.0
	for i := 0; i < n; i++ {
		a, b := proj[i], proj[(i+1)%n]
		signedArea += a.x*b.y - b.x*a.y
	}
	if math.Abs(signedArea) <= epsArea*math.Max(1, basisScale*basisScale) {
		return nil, false
	}
	ccw := signedArea > 0

	// Self-intersecting outlines are not simple polygons: bail out so the
	// caller can take the deterministic legacy path.
	if polygonSelfIntersectsProj(proj) {
		return nil, false
	}

	// Ear clipping. idx holds a CCW-wound working copy in original order.
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	if !ccw {
		for i, j := 0, len(idx)-1; i < j; i, j = i+1, j-1 {
			idx[i], idx[j] = idx[j], idx[i]
		}
	}

	tris := make([]faceCorner, 0, (n-2)*3)
	for len(idx) > 3 {
		clipped := false
		m := len(idx)
		for i := 0; i < m; i++ {
			prev := idx[(i+m-1)%m]
			cur := idx[i]
			next := idx[(i+1)%m]

			a, b, c := proj[prev], proj[cur], proj[next]
			area := (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x)
			if area <= 0 {
				continue // reflex or collinear (straight-on) corner
			}

			// The ear must not contain any other polygon vertex. Collinear
			// points on the ear boundary are allowed: clipping the ear simply
			// drops them from the outline without changing the covered area.
			contains := false
			for _, j := range idx {
				if j == prev || j == cur || j == next {
					continue
				}
				if pointInTriangle(proj[j], a, b, c) {
					contains = true
					break
				}
			}
			if contains {
				continue
			}

			tris = append(tris, cornersInDirection(corners, prev, cur, next, ccw)...)
			idx = append(idx[:i], idx[i+1:]...)
			clipped = true
			break
		}

		if !clipped {
			// No ear found: numeric trouble on a supposedly simple polygon.
			return nil, false
		}
	}

	tris = append(tris, cornersInDirection(corners, idx[0], idx[1], idx[2], ccw)...)

	return tris, true
}

// cornersInDirection emits the triangle (a,b,c) wound the same way as the
// input polygon: CCW ear clipping works on a reversed outline for clockwise
// input, so reverse the emitted corners back to the original winding.
func cornersInDirection(corners []faceCorner, a, b, c int, ccw bool) []faceCorner {
	if ccw {
		return []faceCorner{corners[a], corners[b], corners[c]}
	}
	return []faceCorner{corners[a], corners[c], corners[b]}
}

func pointInTriangle(p, a, b, c vec2) bool {
	d1 := (b.x-a.x)*(p.y-a.y) - (b.y-a.y)*(p.x-a.x)
	d2 := (c.x-b.x)*(p.y-b.y) - (c.y-b.y)*(p.x-b.x)
	d3 := (a.x-c.x)*(p.y-c.y) - (a.y-c.y)*(p.x-c.x)
	neg := d1 < 0 || d2 < 0 || d3 < 0
	pos := d1 > 0 || d2 > 0 || d3 > 0
	return !(neg && pos)
}

// polygonSelfIntersects reports whether the 3D outline has crossing edges.
// It projects onto the best-fit plane using the same basis as triangulation.
func polygonSelfIntersects(corners []faceCorner, vertCoord []float32) bool {
	pts := make([]vec3, len(corners))
	for i, c := range corners {
		p, ok := vertCoordAt(vertCoord, c.vi)
		if !ok {
			return true
		}
		pts[i] = p
	}
	proj := projectOutline(pts)
	if proj == nil {
		return true
	}
	return polygonSelfIntersectsProj(proj)
}

func projectOutline(pts []vec3) []vec2 {
	n := len(pts)
	if n < 3 {
		return nil
	}
	normal := vec3{}
	for i := 0; i < n; i++ {
		a, b := pts[i], pts[(i+1)%n]
		normal.x += (a.y - b.y) * (a.z + b.z)
		normal.y += (a.z - b.z) * (a.x + b.x)
		normal.z += (a.x - b.x) * (a.y + b.y)
	}
	normalLen := length3(normal)
	if normalLen == 0 {
		return nil
	}
	plane := scale3(normal, 1/normalLen)
	axis := vec3{1, 0, 0}
	if math.Abs(plane.x) > 0.9 {
		axis = vec3{0, 1, 0}
	}
	u := cross3(plane, axis)
	uLen := length3(u)
	if uLen == 0 {
		return nil
	}
	u = scale3(u, 1/uLen)
	v := cross3(plane, u)
	proj := make([]vec2, n)
	for i, p := range pts {
		proj[i] = vec2{dot3(p, u), dot3(p, v)}
	}
	return proj
}

// polygonSelfIntersectsProj tests all non-adjacent edge pairs for proper
// crossing. Touching at endpoints or lying collinear does not count.
func polygonSelfIntersectsProj(proj []vec2) bool {
	n := len(proj)
	for i := 0; i < n; i++ {
		a1, a2 := proj[i], proj[(i+1)%n]
		for j := i + 1; j < n; j++ {
			// skip adjacent edges and the closing pair
			if j == i || j == (i+1)%n || (j+1)%n == i {
				continue
			}
			b1, b2 := proj[j], proj[(j+1)%n]
			if segmentsProperlyIntersect(a1, a2, b1, b2) {
				return true
			}
		}
	}
	return false
}

func segmentsProperlyIntersect(a1, a2, b1, b2 vec2) bool {
	d1 := cross2(sub2(a2, a1), sub2(b1, a1))
	d2 := cross2(sub2(a2, a1), sub2(b2, a1))
	d3 := cross2(sub2(b2, b1), sub2(a1, b1))
	d4 := cross2(sub2(b2, b1), sub2(a2, b1))
	return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
		((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))
}

func sub2(a, b vec2) vec2      { return vec2{a.x - b.x, a.y - b.y} }
func cross2(a, b vec2) float64 { return a.x*b.y - a.y*b.x }
