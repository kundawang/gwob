[![license](http://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/udhos/gwob/blob/master/LICENSE)
[![GoDoc](https://godoc.org/github.com/udhos/gwob?status.svg)](http://godoc.org/github.com/udhos/gwob)
[![Go Report Card](https://goreportcard.com/badge/github.com/udhos/gwob)](https://goreportcard.com/report/github.com/udhos/gwob)

# gwob
gwob - Pure Go Golang parser for Wavefront .OBJ 3D geometry file format

# Install

## Install with Go Modules (Go 1.11 or higher)

    git clone https://github.com/udhos/gwob
    cd gwob
    go install

## Install without Go Modules (Go before 1.11)

    go get github.com/udhos/gwob
    cd ~/go/src/github.com/udhos/gwob
    go install github.com/udhos/gwob

# Usage

Import the package in your Go program:

    import "github.com/udhos/gwob"

Example:

    // Error handling omitted for simplicity.

    import "github.com/udhos/gwob"

    options := &gwob.ObjParserOptions{} // parser options

    o, errObj := gwob.NewObjFromFile("gopher.obj", options) // parse/load OBJ

    // Scan OBJ groups
    for _, g := range o.Groups {
        // ...
    }

# Transforming a mesh

Use `TransformAffine` to bring a model from its authoring coordinate system
into the game coordinate system. It returns a new, transformed `Obj` and never
modifies the original mesh. Positions are transformed by the full 4x4 matrix
(including the homogeneous divide); normals use the inverse-transpose rule and
are normalized, so they stay correct under non-uniform scaling. UVs,
materials, groups and indices are preserved.

    // Row-major 4x4 affine matrix: scale (2,4,12) then translate (3,-4,7).
    m := gwob.Matrix4{
        2, 0, 0, 3,
        0, 4, 0, -4,
        0, 0, 12, 7,
        0, 0, 0, 1,
    }

    // KeepFrontFace reverses triangle winding when the matrix contains a
    // reflection, preserving the original front-facing side.
    out, err := o.TransformAffine(m, &gwob.TransformOptions{KeepFrontFace: true})
    if err != nil {
        // singular or non-finite matrix, zero homogeneous w, or float32 overflow
    }

# Example

Run the example:

    cd example
    go run main.go

You can supply a custom input OBJ by setting the env var INPUT:

    INPUT=gopher.obj go run main.go

If you specify any command line argument, the OBJ will be dumped to stdout:

    go run main.go d

See directory [example](example). 

# Documentation

See the [GoDoc](http://godoc.org/github.com/udhos/gwob) documentation.
