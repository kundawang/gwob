package gwob

import (
	"fmt"
	"math"
)

// Matrix4 is a 4x4 affine transformation matrix stored in row-major order:
// the element at row r, column c is indexed by Matrix4[r*4+c].
// Positions are transformed as homogeneous column vectors (x, y, z, 1).
type Matrix4 [16]float64

// TransformOptions configures Obj.TransformAffine.
type TransformOptions struct {
	// KeepFrontFace preserves the original front-facing direction of every
	// triangle when the matrix linear part has a negative determinant
	// (contains a reflection): triangle index winding is reversed, while
	// UV coordinates, materials and group boundaries stay intact.
	// When false, winding is left untouched and reflected triangles become
	// back-facing relative to their transformed normals.
	KeepFrontFace bool
}

// TransformAffine returns a deep copy of the mesh with every vertex position
// transformed by the affine matrix m.
//
// Positions are transformed by the full 4x4 matrix as homogeneous points
// (x, y, z, 1), including the homogeneous divide. Normals are transformed by
// the inverse-transpose of the upper-left 3x3 linear part and then
// normalized, so they stay orthogonal to the transformed surface under
// non-uniform scaling; zero-length normals are kept as zero. Texture
// coordinates, material assignments, group boundaries and vertex indices are
// copied unchanged, except that triangle winding is reversed on reflection
// when options.KeepFrontFace is set.
//
// The receiver mesh is never modified. An error is returned (and nil mesh)
// when m contains a non-finite element, when its upper-left 3x3 part is
// singular or non-finite, when the homogeneous divide uses a zero w, or when
// a transformed value is non-finite or overflows float32.
func (o *Obj) TransformAffine(m Matrix4, options *TransformOptions) (*Obj, error) {
	if options == nil {
		options = &TransformOptions{}
	}

	for i, v := range m {
		if !finiteFloat64(v) {
			return nil, fmt.Errorf("TransformAffine: matrix element at row=%d col=%d is not finite: %v", i/4, i%4, v)
		}
	}

	// Upper-left 3x3 linear part.
	a := [3][3]float64{
		{m[0], m[1], m[2]},
		{m[4], m[5], m[6]},
		{m[8], m[9], m[10]},
	}

	det := det3(a)
	if !finiteFloat64(det) || det == 0 {
		return nil, fmt.Errorf("TransformAffine: singular or non-finite upper-left 3x3 matrix, determinant=%v", det)
	}

	// Normals follow the inverse-transpose rule: n' = (A^-1)^T * n.
	inv := inv3(a, det)
	var nmat [3][3]float64
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			nmat[r][c] = inv[c][r]
		}
	}

	// Deep copy: the receiver mesh must never be rewritten.
	out := &Obj{
		Indices:              append([]int(nil), o.Indices...),
		Coord:                append([]float32(nil), o.Coord...),
		Mtllib:               o.Mtllib,
		BigIndexFound:        o.BigIndexFound,
		TextCoordFound:       o.TextCoordFound,
		NormCoordFound:       o.NormCoordFound,
		StrideSize:           o.StrideSize,
		StrideOffsetPosition: o.StrideOffsetPosition,
		StrideOffsetTexture:  o.StrideOffsetTexture,
		StrideOffsetNormal:   o.StrideOffsetNormal,
	}
	out.Groups = make([]*Group, len(o.Groups))
	for i, g := range o.Groups {
		groupCopy := *g
		out.Groups[i] = &groupCopy
	}

	if len(o.Coord) == 0 {
		return out, nil
	}

	floatsPerStride := o.StrideSize / 4
	posOff := o.StrideOffsetPosition / 4
	normOff := o.StrideOffsetNormal / 4
	strides := len(o.Coord) / floatsPerStride

	for s := 0; s < strides; s++ {
		base := s * floatsPerStride

		// Position: full affine transform with homogeneous divide.
		p := base + posOff
		x, y, z := float64(o.Coord[p]), float64(o.Coord[p+1]), float64(o.Coord[p+2])

		w := m[12]*x + m[13]*y + m[14]*z + m[15]
		if !finiteFloat64(w) || w == 0 {
			return nil, fmt.Errorf("TransformAffine: zero or non-finite homogeneous w=%v at stride=%d", w, s)
		}

		px := (m[0]*x + m[1]*y + m[2]*z + m[3]) / w
		py := (m[4]*x + m[5]*y + m[6]*z + m[7]) / w
		pz := (m[8]*x + m[9]*y + m[10]*z + m[11]) / w
		if !finiteFloat64(px) || !finiteFloat64(py) || !finiteFloat64(pz) {
			return nil, fmt.Errorf("TransformAffine: non-finite transformed position at stride=%d", s)
		}

		fx, fy, fz := float32(px), float32(py), float32(pz)
		if !finiteFloat32(fx) || !finiteFloat32(fy) || !finiteFloat32(fz) {
			return nil, fmt.Errorf("TransformAffine: transformed position overflows float32 at stride=%d", s)
		}
		out.Coord[p], out.Coord[p+1], out.Coord[p+2] = fx, fy, fz

		// Normal: inverse-transpose of the linear part, then normalized.
		if o.NormCoordFound {
			n := base + normOff
			nx0, ny0, nz0 := float64(o.Coord[n]), float64(o.Coord[n+1]), float64(o.Coord[n+2])

			nx := nmat[0][0]*nx0 + nmat[0][1]*ny0 + nmat[0][2]*nz0
			ny := nmat[1][0]*nx0 + nmat[1][1]*ny0 + nmat[1][2]*nz0
			nz := nmat[2][0]*nx0 + nmat[2][1]*ny0 + nmat[2][2]*nz0

			length := math.Sqrt(nx*nx + ny*ny + nz*nz)
			if finiteFloat64(length) && length != 0 {
				nx, ny, nz = nx/length, ny/length, nz/length
				if !finiteFloat64(nx) || !finiteFloat64(ny) || !finiteFloat64(nz) {
					return nil, fmt.Errorf("TransformAffine: non-finite transformed normal at stride=%d", s)
				}
				out.Coord[n], out.Coord[n+1], out.Coord[n+2] = float32(nx), float32(ny), float32(nz)
			}
			// A zero-length normal cannot be normalized: it stays zero.
		}
	}

	// Reflection flips triangle orientation; optionally restore the
	// original front-facing direction by reversing the winding.
	if options.KeepFrontFace && det < 0 {
		for i := 0; i+2 < len(out.Indices); i += 3 {
			out.Indices[i], out.Indices[i+2] = out.Indices[i+2], out.Indices[i]
		}
	}

	return out, nil
}

func det3(a [3][3]float64) float64 {
	return a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1]) -
		a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0]) +
		a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0])
}

// inv3 inverts a 3x3 matrix known to have the given non-zero determinant,
// using the adjugate divided by the determinant.
func inv3(a [3][3]float64, det float64) [3][3]float64 {
	var adj [3][3]float64
	adj[0][0] = a[1][1]*a[2][2] - a[1][2]*a[2][1]
	adj[0][1] = a[0][2]*a[2][1] - a[0][1]*a[2][2]
	adj[0][2] = a[0][1]*a[1][2] - a[0][2]*a[1][1]
	adj[1][0] = a[1][2]*a[2][0] - a[1][0]*a[2][2]
	adj[1][1] = a[0][0]*a[2][2] - a[0][2]*a[2][0]
	adj[1][2] = a[0][2]*a[1][0] - a[0][0]*a[1][2]
	adj[2][0] = a[1][0]*a[2][1] - a[1][1]*a[2][0]
	adj[2][1] = a[0][1]*a[2][0] - a[0][0]*a[2][1]
	adj[2][2] = a[0][0]*a[1][1] - a[0][1]*a[1][0]

	var inv [3][3]float64
	for r := range adj {
		for c := range adj {
			inv[r][c] = adj[r][c] / det
		}
	}
	return inv
}

func finiteFloat64(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func finiteFloat32(v float32) bool {
	f := float64(v)
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}
