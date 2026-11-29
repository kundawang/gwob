package gwob

import (
	"math"
	"testing"
)

// Matrix helpers, kept independent of the implementation in transform.go.

func matIdentity() Matrix4 {
	return Matrix4{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}
}

func matTranslation(tx, ty, tz float64) Matrix4 {
	m := matIdentity()
	m[3], m[7], m[11] = tx, ty, tz
	return m
}

func matScale(sx, sy, sz float64) Matrix4 {
	m := matIdentity()
	m[0], m[5], m[10] = sx, sy, sz
	return m
}

func matRotZ(angle float64) Matrix4 {
	c, s := math.Cos(angle), math.Sin(angle)
	m := matIdentity()
	m[0], m[1] = c, -s
	m[4], m[5] = s, c
	return m
}

func matMul(a, b Matrix4) Matrix4 {
	var r Matrix4
	for row := 0; row < 4; row++ {
		for col := 0; col < 4; col++ {
			var sum float64
			for k := 0; k < 4; k++ {
				sum += a[row*4+k] * b[k*4+col]
			}
			r[row*4+col] = sum
		}
	}
	return r
}

const skewTriObj = `
o skew_triangle
# An oblique (non-axis-aligned) triangle.
v -1.0 -1.0 2.0
v  2.0  0.0 1.5
v  0.5  3.0 0.0
# Geometric face normal (e1 x e2) = (0, 5.25, 10.5) = 2.625 * (0, 2, 4).
# Stored unnormalized (length sqrt(20)) so normalization is exercised too.
vn 0.0 2.0 4.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.0 1.0
f 1/1/1 2/2/1 3/3/1
`

func floatApprox(want, got, eps float64) bool {
	return math.Abs(want-got) <= eps
}

func vertexPos(o *Obj, stride int) (float64, float64, float64) {
	x, y, z := o.VertexCoordinates(stride)
	return float64(x), float64(y), float64(z)
}

func vertexNorm(o *Obj, stride int) (float64, float64, float64) {
	off := o.StrideOffsetNormal / 4
	f := off + stride*(o.StrideSize/4)
	return float64(o.Coord[f]), float64(o.Coord[f+1]), float64(o.Coord[f+2])
}

func vertexUV(o *Obj, stride int) (float64, float64) {
	off := o.StrideOffsetTexture / 4
	f := off + stride*(o.StrideSize/4)
	return float64(o.Coord[f]), float64(o.Coord[f+1])
}

func cross(ax, ay, az, bx, by, bz float64) (float64, float64, float64) {
	return ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx
}

func dot3(ax, ay, az, bx, by, bz float64) float64 {
	return ax*bx + ay*by + az*bz
}

func len3(x, y, z float64) float64 {
	return math.Sqrt(x*x + y*y + z*z)
}

// TestTransformAffineSkewTriangle verifies on an oblique triangle with
// non-uniform scaling (combined with rotation and translation) that every
// transformed normal is orthogonal to both transformed triangle edges, is
// unit length, and keeps the orientation of the geometric face normal.
func TestTransformAffineSkewTriangle(t *testing.T) {
	options := &ObjParserOptions{LogStats: false}

	o, err := NewObjFromBuf("skew", []byte(skewTriObj), options)
	if err != nil {
		t.Fatalf("NewObjFromBuf: %v", err)
	}

	// Non-uniform scale (2, 4, 12) preceded by a 30deg Z rotation and
	// followed by translation (3, -4, 7).
	m := matMul(matTranslation(3, -4, 7), matMul(matRotZ(math.Pi/6), matScale(2, 4, 12)))

	out, err := o.TransformAffine(m, nil)
	if err != nil {
		t.Fatalf("TransformAffine: %v", err)
	}

	// Independent expected positions, computed directly rather than via the
	// production transform code. m = T*R*S means scale first, then rotate,
	// then translate.
	rot := math.Pi / 6
	c, s := math.Cos(rot), math.Sin(rot)
	expected := func(x, y, z float64) (float64, float64, float64) {
		sx, sy, sz := 2*x, 4*y, 12*z
		rx := c*sx - s*sy
		ry := s*sx + c*sy
		return rx + 3, ry - 4, sz + 7
	}

	src := [3][3]float64{{-1, -1, 2}, {2, 0, 1.5}, {0.5, 3, 0}}
	const eps = 1e-5

	for i := 0; i < 3; i++ {
		gx, gy, gz := vertexPos(out, i)
		ex, ey, ez := expected(src[i][0], src[i][1], src[i][2])
		if !floatApprox(ex, gx, eps) || !floatApprox(ey, gy, eps) || !floatApprox(ez, gz, eps) {
			t.Errorf("position %d: want=(%f,%f,%f) got=(%f,%f,%f)", i, ex, ey, ez, gx, gy, gz)
		}
	}

	// Transformed edges from the actual output positions.
	p0x, p0y, p0z := vertexPos(out, 0)
	p1x, p1y, p1z := vertexPos(out, 1)
	p2x, p2y, p2z := vertexPos(out, 2)
	e1x, e1y, e1z := p1x-p0x, p1y-p0y, p1z-p0z
	e2x, e2y, e2z := p2x-p0x, p2y-p0y, p2z-p0z

	gx, gy, gz := cross(e1x, e1y, e1z, e2x, e2y, e2z)
	gl := len3(gx, gy, gz)
	if gl == 0 {
		t.Fatalf("degenerate transformed triangle")
	}
	gx, gy, gz = gx/gl, gy/gl, gz/gl // unit geometric face normal

	for i := 0; i < 3; i++ {
		nx, ny, nz := vertexNorm(out, i)

		// Unit length after normalization.
		if l := len3(nx, ny, nz); !floatApprox(1, l, eps) {
			t.Errorf("normal %d length: want 1 got %f", i, l)
		}

		// Orthogonal to both transformed edges (the inverse-transpose rule).
		if d := dot3(nx, ny, nz, e1x, e1y, e1z); math.Abs(d) > eps {
			t.Errorf("normal %d not orthogonal to edge 1: dot=%f", i, d)
		}
		if d := dot3(nx, ny, nz, e2x, e2y, e2z); math.Abs(d) > eps {
			t.Errorf("normal %d not orthogonal to edge 2: dot=%f", i, d)
		}

		// Same orientation as the geometric face normal (dot of two unit
		// vectors must be ~+1, never -1).
		if d := dot3(nx, ny, nz, gx, gy, gz); !floatApprox(1, d, eps) {
			t.Errorf("normal %d disagrees with geometric normal: dot=%f", i, d)
		}
	}
}

// TestTransformAffineReflectionWinding checks winding handling under a
// negative-determinant (reflection) matrix.
func TestTransformAffineReflectionWinding(t *testing.T) {
	options := &ObjParserOptions{LogStats: false}

	o, err := NewObjFromBuf("skew", []byte(skewTriObj), options)
	if err != nil {
		t.Fatalf("NewObjFromBuf: %v", err)
	}

	// Reflect X: det of the linear part is -1.
	reflect := matScale(-1, 1, 1)

	// Default behavior: winding is preserved, so the reflected triangle is
	// back-facing relative to its transformed normal.
	outDefault, err := o.TransformAffine(reflect, nil)
	if err != nil {
		t.Fatalf("TransformAffine default: %v", err)
	}
	if !sliceEqualInt(o.Indices, outDefault.Indices) {
		t.Errorf("default reflection must keep winding: want=%v got=%v", o.Indices, outDefault.Indices)
	}

	// KeepFrontFace: winding is reversed, restoring the front-facing side.
	keep := &TransformOptions{KeepFrontFace: true}
	outKeep, err := o.TransformAffine(reflect, keep)
	if err != nil {
		t.Fatalf("TransformAffine keep: %v", err)
	}
	wantReversed := []int{o.Indices[2], o.Indices[1], o.Indices[0]}
	if !sliceEqualInt(wantReversed, outKeep.Indices) {
		t.Errorf("reflection with KeepFrontFace must reverse winding: want=%v got=%v", wantReversed, outKeep.Indices)
	}

	const eps = 1e-5

	// Front-facing is a winding property relative to an observer. Define a
	// fixed camera position and check, via the geometric normal of the
	// wound triangle, whether each mode keeps the same side facing it.
	// The triangle vertices must be taken from Indices, since reversing
	// front-face winding changes only the index order, not vertex storage.
	observer := [3]float64{5.0, -6.0, 12.0}

	frontFacing := func(mesh *Obj) bool {
		i0, i1, i2 := mesh.Indices[0], mesh.Indices[1], mesh.Indices[2]
		p0x, p0y, p0z := vertexPos(mesh, i0)
		p1x, p1y, p1z := vertexPos(mesh, i1)
		p2x, p2y, p2z := vertexPos(mesh, i2)
		gx, gy, gz := cross(p1x-p0x, p1y-p0y, p1z-p0z, p2x-p0x, p2y-p0y, p2z-p0z)
		// Vector from the triangle toward the observer.
		vx, vy, vz := observer[0]-p0x, observer[1]-p0y, observer[2]-p0z
		return dot3(gx, gy, gz, vx, vy, vz) > 0
	}

	before := frontFacing(o)

	// Default: winding is kept, so reflection flips which side faces the
	// fixed observer. The stored normal keeps pointing at the original side.
	if frontFacing(outDefault) == before {
		t.Errorf("default reflection must flip front-facing side relative to a fixed observer")
	}
	if d := geometricNormalDot(outDefault); !floatApprox(-1, d, eps) {
		t.Errorf("default reflection stored-vs-geometric normal dot: want -1 got %f", d)
	}

	// KeepFrontFace: reversing winding restores the original side toward the
	// same fixed observer.
	if frontFacing(outKeep) != before {
		t.Errorf("KeepFrontFace must preserve the front-facing side relative to a fixed observer")
	}
}

// geometricNormalDot compares the stored transformed normal of vertex 0 with
// the unit geometric normal implied by the triangle's current index winding.
func geometricNormalDot(mesh *Obj) float64 {
	i0, i1, i2 := mesh.Indices[0], mesh.Indices[1], mesh.Indices[2]
	p0x, p0y, p0z := vertexPos(mesh, i0)
	p1x, p1y, p1z := vertexPos(mesh, i1)
	p2x, p2y, p2z := vertexPos(mesh, i2)
	gx, gy, gz := cross(p1x-p0x, p1y-p0y, p1z-p0z, p2x-p0x, p2y-p0y, p2z-p0z)
	gl := len3(gx, gy, gz)
	gx, gy, gz = gx/gl, gy/gl, gz/gl
	nx, ny, nz := vertexNorm(mesh, i0)
	return dot3(nx, ny, nz, gx, gy, gz)
}

// TestTransformAffineInvariants verifies that UVs, material references,
// group boundaries and the source mesh itself stay intact.
func TestTransformAffineInvariants(t *testing.T) {
	options := &ObjParserOptions{LogStats: false}

	o, err := NewObjFromBuf("cube", []byte(cubeObj), options)
	if err != nil {
		t.Fatalf("NewObjFromBuf: %v", err)
	}

	originalCoord := append([]float32(nil), o.Coord...)
	originalIndices := append([]int(nil), o.Indices...)

	// Rotation + non-uniform scale + translation, determinant positive.
	m := matMul(matTranslation(3, -4, 7), matMul(matRotZ(math.Pi/6), matScale(2, 4, 12)))
	out, err := o.TransformAffine(m, &TransformOptions{KeepFrontFace: true})
	if err != nil {
		t.Fatalf("TransformAffine: %v", err)
	}

	// Indices and group boundaries are untouched for a positive determinant.
	if !sliceEqualInt(originalIndices, out.Indices) {
		t.Errorf("indices changed: want=%v got=%v", originalIndices, out.Indices)
	}
	if len(out.Groups) != len(o.Groups) {
		t.Fatalf("group count changed: want=%d got=%d", len(o.Groups), len(out.Groups))
	}
	for i, g := range o.Groups {
		got := out.Groups[i]
		if g.Name != got.Name || g.Usemtl != got.Usemtl || g.Smooth != got.Smooth ||
			g.IndexBegin != got.IndexBegin || g.IndexCount != got.IndexCount {
			t.Errorf("group %d changed: want=%+v got=%+v", i, *g, *got)
		}
	}
	if out.Mtllib != o.Mtllib {
		t.Errorf("mtllib changed: want=%q got=%q", o.Mtllib, out.Mtllib)
	}

	// Every UV pair must survive byte-for-byte.
	strides := o.NumberOfElements()
	for i := 0; i < strides; i++ {
		u0, v0 := vertexUV(o, i)
		u1, v1 := vertexUV(out, i)
		if u0 != u1 || v0 != v1 {
			t.Errorf("UV changed at stride %d: want=(%v,%v) got=(%v,%v)", i, u0, v0, u1, v1)
		}
	}

	// The source mesh must not be rewritten.
	if !sliceEqualFloat(originalCoord, o.Coord) {
		t.Errorf("source Coord was modified")
	}
	if !sliceEqualInt(originalIndices, o.Indices) {
		t.Errorf("source Indices was modified")
	}

	// Mutating the result must not reach the source (deep copy of Coord).
	out.Coord[0] += 100
	if !sliceEqualFloat(originalCoord, o.Coord) {
		t.Errorf("source Coord aliases result storage")
	}
}

// TestTransformAffineTranslationAndIdentity checks the simplest cases:
// identity leaves everything identical and translation never touches normals.
func TestTransformAffineTranslationAndIdentity(t *testing.T) {
	options := &ObjParserOptions{LogStats: false}

	o, err := NewObjFromBuf("cube", []byte(cubeObj), options)
	if err != nil {
		t.Fatalf("NewObjFromBuf: %v", err)
	}

	id, err := o.TransformAffine(matIdentity(), nil)
	if err != nil {
		t.Fatalf("identity TransformAffine: %v", err)
	}
	if !sliceEqualFloat(o.Coord, id.Coord) {
		t.Errorf("identity transform changed Coord")
	}

	trans, err := o.TransformAffine(matTranslation(10, -20, 30), nil)
	if err != nil {
		t.Fatalf("translation TransformAffine: %v", err)
	}
	for i := 0; i < o.NumberOfElements(); i++ {
		ox, oy, oz := vertexPos(o, i)
		tx, ty, tz := vertexPos(trans, i)
		const eps = 1e-5
		if !floatApprox(ox+10, tx, eps) || !floatApprox(oy-20, ty, eps) || !floatApprox(oz+30, tz, eps) {
			t.Errorf("translation position %d: want=(%f,%f,%f) got=(%f,%f,%f)", i, ox+10, oy-20, oz+30, tx, ty, tz)
		}
		// Normals are exactly preserved by a pure translation.
		onx, ony, onz := vertexNorm(o, i)
		tnx, tny, tnz := vertexNorm(trans, i)
		if onx != tnx || ony != tny || onz != tnz {
			t.Errorf("translation changed normal %d: want=(%v,%v,%v) got=(%v,%v,%v)", i, onx, ony, onz, tnx, tny, tnz)
		}
	}
}

// TestTransformAffineErrors requires explicit, well-defined failures for
// singular and non-finite matrices, and for float32 overflow.
func TestTransformAffineErrors(t *testing.T) {
	options := &ObjParserOptions{LogStats: false}

	o, err := NewObjFromBuf("skew", []byte(skewTriObj), options)
	if err != nil {
		t.Fatalf("NewObjFromBuf: %v", err)
	}
	originalCoord := append([]float32(nil), o.Coord...)

	// Singular: zero scale on Y collapses the volume.
	if got, err := o.TransformAffine(matScale(2, 0, 3), nil); err == nil {
		t.Errorf("singular matrix: expected error, got mesh=%v", got != nil)
	}

	// Non-finite element: NaN.
	nan := matIdentity()
	nan[5] = math.NaN()
	if got, err := o.TransformAffine(nan, nil); err == nil {
		t.Errorf("NaN matrix: expected error, got mesh=%v", got != nil)
	}

	// Non-finite element: +Inf.
	inf := matIdentity()
	inf[10] = math.Inf(1)
	if got, err := o.TransformAffine(inf, nil); err == nil {
		t.Errorf("Inf matrix: expected error, got mesh=%v", got != nil)
	}

	// Finite in float64 but overflowing float32 positions.
	overflow := matScale(1e39, 1, 1)
	if got, err := o.TransformAffine(overflow, nil); err == nil {
		t.Errorf("float32 overflow: expected error, got mesh=%v", got != nil)
	}

	// Failed transforms leave the source untouched.
	if !sliceEqualFloat(originalCoord, o.Coord) {
		t.Errorf("source Coord modified by a failed transform")
	}
}

// TestTransformAffineEmptyMesh covers an empty mesh (no vertex data).
func TestTransformAffineEmptyMesh(t *testing.T) {
	empty, err := NewObjFromVertex("empty", []float32{}, []int{})
	if err != nil {
		t.Fatalf("NewObjFromVertex: %v", err)
	}
	out, err := empty.TransformAffine(matTranslation(1, 2, 3), nil)
	if err != nil {
		t.Fatalf("empty mesh TransformAffine: %v", err)
	}
	if len(out.Coord) != 0 || len(out.Indices) != 0 {
		t.Errorf("empty mesh produced data: coord=%d indices=%d", len(out.Coord), len(out.Indices))
	}
}

// TestTransformAffineNoNormals covers a mesh parsed without any vn lines:
// positions still transform and no normal slot is touched.
func TestTransformAffineNoNormals(t *testing.T) {
	noNormalsObj := `
o no_normals
v 1 2 3
v 4 5 6
v 7 8 9
f 1 2 3
`
	options := &ObjParserOptions{LogStats: false}

	o, err := NewObjFromBuf("noNormals", []byte(noNormalsObj), options)
	if err != nil {
		t.Fatalf("NewObjFromBuf: %v", err)
	}
	if o.NormCoordFound {
		t.Fatalf("test mesh unexpectedly contains normals")
	}

	m := matMul(matTranslation(3, -4, 7), matMul(matRotZ(math.Pi/6), matScale(2, 4, 12)))
	out, err := o.TransformAffine(m, nil)
	if err != nil {
		t.Fatalf("TransformAffine: %v", err)
	}
	if out.NormCoordFound {
		t.Errorf("transform must not synthesize normals")
	}
	if out.StrideSize != o.StrideSize {
		t.Errorf("stride changed: want=%d got=%d", o.StrideSize, out.StrideSize)
	}

	// Position still transformed correctly: scale first, then rotate, translate.
	x, y, z := vertexPos(out, 0)
	rot := math.Pi / 6
	c, s := math.Cos(rot), math.Sin(rot)
	sx, sy := 2.0*1, 4.0*2
	ex := c*sx - s*sy + 3
	ey := s*sx + c*sy - 4
	ez := 12.0*3 + 7
	const eps = 1e-5
	if !floatApprox(ex, x, eps) || !floatApprox(ey, y, eps) || !floatApprox(ez, z, eps) {
		t.Errorf("position: want=(%f,%f,%f) got=(%f,%f,%f)", ex, ey, ez, x, y, z)
	}
}

// TestTransformAffineZeroNormal makes sure a degenerate (zero-length) normal
// is kept zero instead of producing NaN during normalization.
func TestTransformAffineZeroNormal(t *testing.T) {
	zeroNormalObj := `
o zero_normal
v 1 2 3
v 4 5 6
v 7 8 9
vn 0 0 0
f 1//1 2//1 3//1
`
	options := &ObjParserOptions{LogStats: false}

	o, err := NewObjFromBuf("zeroNormal", []byte(zeroNormalObj), options)
	if err != nil {
		t.Fatalf("NewObjFromBuf: %v", err)
	}

	out, err := o.TransformAffine(matScale(2, 4, 12), nil)
	if err != nil {
		t.Fatalf("TransformAffine: %v", err)
	}
	for i := 0; i < out.NumberOfElements(); i++ {
		nx, ny, nz := vertexNorm(out, i)
		if nx != 0 || ny != 0 || nz != 0 {
			t.Errorf("zero normal %d must stay zero, got=(%f,%f,%f)", i, nx, ny, nz)
		}
	}
}

// TestTransformAffineNegativeScale exercises negative scales without
// reflection-winding reversal: determinant sign drives only winding handling.
func TestTransformAffineNegativeScale(t *testing.T) {
	options := &ObjParserOptions{LogStats: false}

	o, err := NewObjFromBuf("skew", []byte(skewTriObj), options)
	if err != nil {
		t.Fatalf("NewObjFromBuf: %v", err)
	}

	// Two negative scales: determinant is positive (rotation, not reflection),
	// so KeepFrontFace must leave the winding alone.
	m := matScale(-2, -4, 12)
	out, err := o.TransformAffine(m, &TransformOptions{KeepFrontFace: true})
	if err != nil {
		t.Fatalf("TransformAffine: %v", err)
	}
	if !sliceEqualInt(o.Indices, out.Indices) {
		t.Errorf("positive-determinant transform must keep winding: want=%v got=%v", o.Indices, out.Indices)
	}

	// Spot-check a position.
	gx, gy, gz := vertexPos(out, 0) // source (-1,-1,2)
	const eps = 1e-5
	if !floatApprox(2, gx, eps) || !floatApprox(4, gy, eps) || !floatApprox(24, gz, eps) {
		t.Errorf("position: want=(2,4,24) got=(%f,%f,%f)", gx, gy, gz)
	}
}

// TestTransformAffineHomogeneousDivide exercises the full 4x4 path where the
// homogeneous w differs from 1, including the zero-w rejection.
func TestTransformAffineHomogeneousDivide(t *testing.T) {
	options := &ObjParserOptions{LogStats: false}

	o, err := NewObjFromBuf("skew", []byte(skewTriObj), options)
	if err != nil {
		t.Fatalf("NewObjFromBuf: %v", err)
	}

	// Identity linear part, but bottom row (0,0,1,4): w = z + 4.
	// For vertex 0 at z=2, w=6 and the point divides by 6.
	m := matIdentity()
	m[14] = 1 // row 3, col 2
	m[15] = 4 // row 3, col 3: bottom row (0,0,1,4), w = z + 4

	out, err := o.TransformAffine(m, nil)
	if err != nil {
		t.Fatalf("TransformAffine: %v", err)
	}

	gx, gy, gz := vertexPos(out, 0) // source (-1,-1,2), w = 2+4 = 6
	const eps = 1e-6
	if !floatApprox(-1.0/6, gx, eps) || !floatApprox(-1.0/6, gy, eps) || !floatApprox(2.0/6, gz, eps) {
		t.Errorf("homogeneous divide position: want=(%f,%f,%f) got=(%f,%f,%f)", -1.0/6, -1.0/6, 2.0/6, gx, gy, gz)
	}

	// A point landing on the w=0 plane must be rejected with a clear error.
	zeroW := matIdentity()
	zeroW[14] = 1 // row 3, col 2
	zeroW[15] = 0 // bottom row (0,0,1,0): w = z; vertex 2 has z=0 -> w=0
	if got, err := o.TransformAffine(zeroW, nil); err == nil {
		t.Errorf("zero homogeneous w: expected error, got mesh=%v", got != nil)
	}
}
