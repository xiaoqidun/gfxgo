// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package gfxgo

import (
	"context"
	"encoding/binary"
	"image"
	"image/color"
	"math"
	"math/bits"
	"sync"
)

// 解析面积抗锯齿亚像素定点常量、128x128稠密光栅化像素阈值与2D分桶最大瓦片数
const (
	aaShift           = 8
	aaScale           = 1 << aaShift
	aaMask            = aaScale - 1
	denseMaxPixels    = 16384
	flatPath2DMaxTile = 16384
)

// rasterizerPool与flatPathPool复用解析光栅器与帧级展平边表，ciuraGaps为希尔排序最优步长表
var (
	rasterizerPool = sync.Pool{
		New: func() any {
			return new(analyticRasterizer)
		},
	}
	flatPathPool = sync.Pool{
		New: func() any {
			return new(compiledFlatPath)
		},
	}
	ciuraGaps          = [...]int{44842, 19930, 8858, 3937, 1750, 701, 301, 132, 57, 23, 10, 4, 1}
	aaFullCovPerX32LUT [1025]uint64
	aaFullStepCov32LUT [1025]uint64
)

// aaCell 保存单个像素在当前扫描行内的累计垂直覆盖高度与二倍面积
type aaCell struct {
	x     int32
	cover int32
	area  int32
	next  int32
}

// aaSpan 表示单条水平覆盖率跨度，供结构体复用批缓冲零逃逸批量回调
type aaSpan struct {
	y   int32
	x0  int32
	x1  int32
	cov uint8
}

// denseCell 将单个像素的累计覆盖与二倍面积紧邻布局以消除L1缓存组冲突并支持单条64位零值判定
type denseCell struct {
	cover int32
	area  int32
}

// flatEdge 保存设备空间已展平的单条有向非水平线段，用于帧级跨瓦片共享复用
type flatEdge struct {
	x0, y0 float64
	x1, y1 float64
}

// flatEdgeRowSpan 保存2D分桶首遍裁剪产生的单边单行水平桶范围，消除次遍重复浮点裁剪
type flatEdgeRowSpan struct {
	edgeIdx int32
	rowBase int32
	c0      int32
	c1      int32
}

// compiledFlatPath 保存按128px瓦片行或2D瓦片网格分桶的紧凑Arena边表及左侧绕数前缀和，消除跨多瓦片路径重复展平与冗余边扫描
type compiledFlatPath struct {
	regionMinX  int
	regionMinY  int
	regionMaxY  int
	minTileRow  int
	rowCount    int
	minTileCol  int
	colCount    int
	useTileX    bool
	edges       []flatEdge
	edgeRanges  [][2]int32
	rowOff      []int32
	edgeIdx     []int32
	leftWinding []int32
	hasLeft     []bool
	spanBuf     []flatEdgeRowSpan
	writePos    []int32
}

// analyticRasterizer 实现基于256级解析面积覆盖、128x128位图活跃跨度稠密数组与24.8定点DDA的单遍零分配光栅化器
type analyticRasterizer struct {
	clip       image.Rectangle
	cells      []aaCell
	rowHead    []int32
	activeRows []int32
	rowCells   []aaCell
	dense      bool
	denseBit   bool
	denseW     int
	denseCells []denseCell
	rowMask    [tileSize][2]uint64
	rowMinX    []int32
	rowMaxX    []int32
	minY       int
	maxY       int
	spanBatch  [64]aaSpan
}

// init 预建满行覆盖率256的32.32定点亚像素斜率与整像素步进查找表
func init() {
	for k := uint64(1); k < uint64(len(aaFullCovPerX32LUT)); k++ {
		aaFullCovPerX32LUT[k] = (uint64(aaScale) << 32) / k
		aaFullStepCov32LUT[k] = (uint64(aaScale) << (32 + aaShift)) / k
	}
}

// aaScaleCov32 以零溢出纯整型计算32.32定点覆盖值floor((dist*absCov<<32)/adx)
// 入参: dist 水平推进亚像素距离(dist<adx), absCov 行覆盖绝对值[1..256], adx 线段水平总亚像素跨度(>=1)
// 返回: uint64 32.32定点覆盖值
func aaScaleCov32(dist, absCov, adx uint64) uint64 {
	if dist < (1 << 24) {
		return ((dist * absCov) << 32) / adx
	}
	hi, lo := bits.Mul64(dist, absCov)
	q, rem := bits.Div64(hi, lo, adx)
	frac, _ := bits.Div64(rem, 0, adx)
	return (q << 32) | (frac >> 32)
}

// acquireRasterizer 从复用池借出并初始化裁剪区域的解析光栅器
// 入参: clip 目标像素裁剪矩形
// 返回: *analyticRasterizer 光栅器实例
func acquireRasterizer(clip image.Rectangle) *analyticRasterizer {
	r := rasterizerPool.Get().(*analyticRasterizer)
	r.reset(clip)
	return r
}

// releaseRasterizer 将光栅器归还复用池（仅清零活跃跨度并按上限截断超大临时缓冲）
// 入参: r 光栅器实例
func releaseRasterizer(r *analyticRasterizer) {
	if r == nil {
		return
	}
	if r.dense {
		if r.minY < r.maxY {
			r.clearDenseActive()
			r.minY = r.maxY
		}
	} else {
		for _, row := range r.activeRows {
			if int(row) < len(r.rowHead) {
				r.rowHead[row] = -1
			}
		}
		r.activeRows = r.activeRows[:0]
		r.cells = r.cells[:0]
	}
	if cap(r.denseCells) > denseMaxPixels {
		r.denseCells = nil
	}
	if cap(r.cells) > 8192 {
		r.cells = nil
	}
	if cap(r.activeRows) > 1024 {
		r.activeRows = nil
	}
	if cap(r.rowCells) > 1024 {
		r.rowCells = nil
	}
	if cap(r.rowHead) > 2048 {
		r.rowHead = nil
	}
	if cap(r.rowMinX) > 1024 {
		r.rowMinX = nil
		r.rowMaxX = nil
	}
	rasterizerPool.Put(r)
}

// releaseFlatPath 按容量上限截断切片后将帧级预展平边表归还池复用
// 入参: fp 待归还的帧级分桶边表
func releaseFlatPath(fp *compiledFlatPath) {
	if fp == nil {
		return
	}
	if cap(fp.edges) > 16384 {
		fp.edges = nil
	} else {
		fp.edges = fp.edges[:0]
	}
	if cap(fp.edgeRanges) > 16384 {
		fp.edgeRanges = nil
	} else {
		fp.edgeRanges = fp.edgeRanges[:0]
	}
	if cap(fp.rowOff) > 16384 {
		fp.rowOff = nil
	} else {
		fp.rowOff = fp.rowOff[:0]
	}
	if cap(fp.edgeIdx) > 65536 {
		fp.edgeIdx = nil
	} else {
		fp.edgeIdx = fp.edgeIdx[:0]
	}
	if cap(fp.leftWinding) > 65536 {
		fp.leftWinding = nil
	} else {
		fp.leftWinding = fp.leftWinding[:0]
	}
	if cap(fp.hasLeft) > 16384 {
		fp.hasLeft = nil
	} else {
		fp.hasLeft = fp.hasLeft[:0]
	}
	if cap(fp.spanBuf) > 32768 {
		fp.spanBuf = nil
	} else {
		fp.spanBuf = fp.spanBuf[:0]
	}
	if cap(fp.writePos) > 16384 {
		fp.writePos = nil
	} else {
		fp.writePos = fp.writePos[:0]
	}
	fp.useTileX = false
	flatPathPool.Put(fp)
}

// compileFlatPath 从复用池借出并在帧级一次性将路径展平为按128px瓦片行或2D瓦片网格分桶的紧凑边表
// 入参: path 源路径, m 变换矩阵, region 渲染视口, tol 设备像素容差
// 返回: *compiledFlatPath 帧级分桶边表（无可见边时返回nil，使用完毕须调用releaseFlatPath归还）
func compileFlatPath(path Path, m Matrix, region image.Rectangle, tol float64) *compiledFlatPath {
	fp, _ := compileFlatPathContext(nil, path, m, region, tol)
	return fp
}

// compileFlatPathContext 在取消上下文约束下将路径展平为帧级分桶边表
// 入参: ctx 可选取消Context, path 源路径, m 变换矩阵, region 渲染视口, tol 设备像素容差
// 返回: *compiledFlatPath 帧级分桶边表, error 取消或溢出错误
func compileFlatPathContext(ctx context.Context, path Path, m Matrix, region image.Rectangle, tol float64) (*compiledFlatPath, error) {
	if path.Empty() || region.Empty() || !m.Finite() {
		return nil, nil
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	if tol <= 0 {
		tol = 0.25
	}
	minXf := float64(region.Min.X)
	minYf := float64(region.Min.Y)
	maxYf := float64(region.Max.Y)
	fp := flatPathPool.Get().(*compiledFlatPath)
	fail := func(err error) (*compiledFlatPath, error) {
		releaseFlatPath(fp)
		return nil, err
	}
	needEdges := min(len(path.data.verbs)+8, 65536)
	if cap(fp.edges) < needEdges {
		fp.edges = make([]flatEdge, 0, needEdges)
	}
	edges := fp.edges[:0]
	var buildErr error
	pushEdge := func(p0, p1 Point) {
		if buildErr != nil {
			return
		}
		if p0.Y == p1.Y || !(math.Abs(p0.X)+math.Abs(p0.Y)+math.Abs(p1.X)+math.Abs(p1.Y) <= 1e15) {
			return
		}
		if (p0.Y <= minYf && p1.Y <= minYf) || (p0.Y >= maxYf && p1.Y >= maxYf) {
			return
		}
		if len(edges) >= math.MaxInt32 {
			buildErr = ErrInvalid
			return
		}
		edges = append(edges, flatEdge{x0: p0.X, y0: p0.Y, x1: p1.X, y1: p1.Y})
		if ctx != nil && len(edges)&255 == 0 {
			if err := ctx.Err(); err != nil {
				buildErr = err
			}
		}
	}
	pushQuad := func(p0, p1, p2 Point) {
		if buildErr != nil {
			return
		}
		ax := p0.X - 2*p1.X + p2.X
		ay := p0.Y - 2*p1.Y + p2.Y
		n := quadFlatSteps(ax*ax+ay*ay, tol)
		if n <= 1 {
			pushEdge(p0, p2)
			return
		}
		if n > bezierFwdDiffMaxSteps {
			prev := p0
			subdivideQuadExact(p0, p1, p2, tol*tol*16, 0, func(next Point) {
				if buildErr == nil {
					pushEdge(prev, next)
					prev = next
				}
			})
			return
		}
		dt := 1.0 / float64(n)
		dt2 := dt * dt
		bx := 2 * (p1.X - p0.X)
		by := 2 * (p1.Y - p0.Y)
		x, y := p0.X, p0.Y
		dx := bx*dt + ax*dt2
		dy := by*dt + ay*dt2
		ddx := 2 * ax * dt2
		ddy := 2 * ay * dt2
		prev := p0
		for i := 1; i < n; i++ {
			if buildErr != nil {
				return
			}
			if i&31 == 0 {
				t := float64(i) * dt
				u := 1 - t
				x = u*u*p0.X + 2*u*t*p1.X + t*t*p2.X
				y = u*u*p0.Y + 2*u*t*p1.Y + t*t*p2.Y
				dx = (bx+2*ax*t)*dt + ax*dt2
				dy = (by+2*ay*t)*dt + ay*dt2
			} else {
				x += dx
				y += dy
				dx += ddx
				dy += ddy
			}
			next := Point{X: x, Y: y}
			pushEdge(prev, next)
			prev = next
		}
		pushEdge(prev, p2)
	}
	pushCubic := func(p0, p1, p2, p3 Point) {
		if buildErr != nil {
			return
		}
		d1x := p0.X - 2*p1.X + p2.X
		d1y := p0.Y - 2*p1.Y + p2.Y
		d2x := p1.X - 2*p2.X + p3.X
		d2y := p1.Y - 2*p2.Y + p3.Y
		n := cubicFlatSteps(max(d1x*d1x+d1y*d1y, d2x*d2x+d2y*d2y), tol)
		if n <= 1 {
			pushEdge(p0, p3)
			return
		}
		if n > bezierFwdDiffMaxSteps {
			prev := p0
			thresh := tol * (4.0 / 3.0)
			subdivideCubicExact(p0, p1, p2, p3, thresh*thresh, 0, func(next Point) {
				if buildErr == nil {
					pushEdge(prev, next)
					prev = next
				}
			})
			return
		}
		dt := 1.0 / float64(n)
		dt2 := dt * dt
		dt3 := dt2 * dt
		ax := -p0.X + 3*p1.X - 3*p2.X + p3.X
		ay := -p0.Y + 3*p1.Y - 3*p2.Y + p3.Y
		bx := 3 * d1x
		by := 3 * d1y
		cx := 3 * (p1.X - p0.X)
		cy := 3 * (p1.Y - p0.Y)
		x, y := p0.X, p0.Y
		dx := ax*dt3 + bx*dt2 + cx*dt
		dy := ay*dt3 + by*dt2 + cy*dt
		dddx := 6 * ax * dt3
		dddy := 6 * ay * dt3
		ddx := dddx + 2*bx*dt2
		ddy := dddy + 2*by*dt2
		prev := p0
		for i := 1; i < n; i++ {
			if buildErr != nil {
				return
			}
			if i&31 == 0 {
				t := float64(i) * dt
				u := 1 - t
				uu, tt := u*u, t*t
				x = uu*u*p0.X + 3*uu*t*p1.X + 3*u*tt*p2.X + tt*t*p3.X
				y = uu*u*p0.Y + 3*uu*t*p1.Y + 3*u*tt*p2.Y + tt*t*p3.Y
				dx = (3*ax*tt+2*bx*t+cx)*dt + (3*ax*t+bx)*dt2 + ax*dt3
				dy = (3*ay*tt+2*by*t+cy)*dt + (3*ay*t+by)*dt2 + ay*dt3
				ddx = (6*ax*t+2*bx)*dt2 + dddx
				ddy = (6*ay*t+2*by)*dt2 + dddy
			} else {
				x += dx
				y += dy
				dx += ddx
				dy += ddy
				ddx += dddx
				ddy += dddy
			}
			next := Point{X: x, Y: y}
			pushEdge(prev, next)
			prev = next
		}
		pushEdge(prev, p3)
	}
	d := path.data
	verbs, pts, weights := d.verbs, d.points, d.weights
	var cur, start, srcCur, srcStart Point
	hasOpen := false
	if m.IsAffine() {
		m0, m1, m2, m3, m4, m5 := m[0], m[1], m[2], m[3], m[4], m[5]
		pi, wi := 0, 0
		for vi, v := range verbs {
			if buildErr != nil {
				break
			}
			if ctx != nil && vi&63 == 0 {
				if err := ctx.Err(); err != nil {
					buildErr = err
					break
				}
			}
			switch v {
			case VerbMove:
				if hasOpen && cur != start {
					pushEdge(cur, start)
				}
				p0 := pts[pi]
				pi++
				tp := Point{X: m0*p0.X + m1*p0.Y + m2, Y: m3*p0.X + m4*p0.Y + m5}
				cur, start, hasOpen = tp, tp, true
			case VerbLine:
				p0 := pts[pi]
				pi++
				tp := Point{X: m0*p0.X + m1*p0.Y + m2, Y: m3*p0.X + m4*p0.Y + m5}
				if !hasOpen {
					cur, start, hasOpen = tp, tp, true
				} else {
					pushEdge(cur, tp)
					cur = tp
				}
			case VerbQuad:
				q0, q1 := pts[pi], pts[pi+1]
				pi += 2
				p1 := Point{X: m0*q0.X + m1*q0.Y + m2, Y: m3*q0.X + m4*q0.Y + m5}
				p2 := Point{X: m0*q1.X + m1*q1.Y + m2, Y: m3*q1.X + m4*q1.Y + m5}
				pushQuad(cur, p1, p2)
				cur = p2
			case VerbCubic:
				q0, q1, q2 := pts[pi], pts[pi+1], pts[pi+2]
				pi += 3
				p1 := Point{X: m0*q0.X + m1*q0.Y + m2, Y: m3*q0.X + m4*q0.Y + m5}
				p2 := Point{X: m0*q1.X + m1*q1.Y + m2, Y: m3*q1.X + m4*q1.Y + m5}
				p3 := Point{X: m0*q2.X + m1*q2.Y + m2, Y: m3*q2.X + m4*q2.Y + m5}
				pushCubic(cur, p1, p2, p3)
				cur = p3
			case VerbConic:
				q0, q1 := pts[pi], pts[pi+1]
				w := weights[wi]
				pi += 2
				wi++
				p1 := Point{X: m0*q0.X + m1*q0.Y + m2, Y: m3*q0.X + m4*q0.Y + m5}
				p2 := Point{X: m0*q1.X + m1*q1.Y + m2, Y: m3*q1.X + m4*q1.Y + m5}
				prev := cur
				FlattenConic(cur, p1, p2, w, tol, func(next Point) {
					pushEdge(prev, next)
					prev = next
				})
				cur = p2
			case VerbClose:
				if hasOpen && cur != start {
					pushEdge(cur, start)
				}
				cur, hasOpen = start, false
			}
		}
		if buildErr == nil && hasOpen && cur != start {
			pushEdge(cur, start)
		}
	} else {
		invTol := tol / max(m.MaxScale(), 1e-6)
		pi, wi := 0, 0
		for vi, v := range verbs {
			if buildErr != nil {
				break
			}
			if ctx != nil && vi&63 == 0 {
				if err := ctx.Err(); err != nil {
					buildErr = err
					break
				}
			}
			switch v {
			case VerbMove:
				if hasOpen && cur != start {
					pushEdge(cur, start)
				}
				p0 := pts[pi]
				pi++
				tp := m.TransformPoint(p0)
				cur, start, srcCur, srcStart, hasOpen = tp, tp, p0, p0, true
			case VerbLine:
				p0 := pts[pi]
				pi++
				tp := m.TransformPoint(p0)
				if !hasOpen {
					cur, start, srcCur, srcStart, hasOpen = tp, tp, p0, p0, true
				} else {
					pushEdge(cur, tp)
					cur, srcCur = tp, p0
				}
			case VerbQuad:
				q0, q1 := pts[pi], pts[pi+1]
				pi += 2
				prev := cur
				FlattenQuad(srcCur, q0, q1, invTol, func(next Point) {
					tp := m.TransformPoint(next)
					pushEdge(prev, tp)
					prev = tp
				})
				cur, srcCur = prev, q1
			case VerbCubic:
				q0, q1, q2 := pts[pi], pts[pi+1], pts[pi+2]
				pi += 3
				prev := cur
				FlattenCubic(srcCur, q0, q1, q2, invTol, func(next Point) {
					tp := m.TransformPoint(next)
					pushEdge(prev, tp)
					prev = tp
				})
				cur, srcCur = prev, q2
			case VerbConic:
				q0, q1 := pts[pi], pts[pi+1]
				w := weights[wi]
				pi += 2
				wi++
				prev := cur
				FlattenConic(srcCur, q0, q1, w, invTol, func(next Point) {
					tp := m.TransformPoint(next)
					pushEdge(prev, tp)
					prev = tp
				})
				cur, srcCur = prev, q1
			case VerbClose:
				if hasOpen && cur != start {
					pushEdge(cur, start)
				}
				cur, srcCur, hasOpen = start, srcStart, false
			}
		}
		if buildErr == nil && hasOpen && cur != start {
			pushEdge(cur, start)
		}
	}
	fp.edges = edges
	if buildErr != nil {
		return fail(buildErr)
	}
	if len(edges) == 0 {
		return fail(nil)
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return fail(err)
		}
	}
	totalRows := (region.Dy() + tileSize - 1) / tileSize
	totalCols := (region.Dx() + tileSize - 1) / tileSize
	if cap(fp.edgeRanges) < len(edges) {
		fp.edgeRanges = make([][2]int32, len(edges))
	}
	edgeRanges := fp.edgeRanges[:len(edges)]
	minRow := totalRows
	maxRow := -1
	minCol := totalCols
	maxCol := -1
	const invTileSize = 1.0 / float64(tileSize)
	for i, e := range edges {
		yLo, yHi := e.y0, e.y1
		if yLo > yHi {
			yLo, yHi = yHi, yLo
		}
		if yLo < minYf {
			yLo = minYf
		}
		if yHi > maxYf {
			yHi = maxYf
		}
		r0 := int(math.Floor(yLo-minYf)) / tileSize
		r1 := int(math.Ceil(yHi-minYf)-1) / tileSize
		if r0 < 0 {
			r0 = 0
		}
		if r1 < r0 {
			r1 = r0
		}
		if r1 >= totalRows {
			r1 = totalRows - 1
		}
		edgeRanges[i] = [2]int32{int32(r0), int32(r1)}
		if r0 < minRow {
			minRow = r0
		}
		if r1 > maxRow {
			maxRow = r1
		}
		xLo, xHi := e.x0, e.x1
		if xLo > xHi {
			xLo, xHi = xHi, xLo
		}
		c0 := int(math.Floor((xLo - minXf) * invTileSize))
		c1 := int(math.Ceil((xHi-minXf)*invTileSize)) - 1
		if c0 < 0 {
			c0 = 0
		}
		if c1 >= totalCols {
			c1 = totalCols - 1
		}
		if c0 < minCol {
			minCol = c0
		}
		if c1 > maxCol {
			maxCol = c1
		}
	}
	if minRow > maxRow {
		return fail(nil)
	}
	rowCount := maxRow - minRow + 1
	fp.regionMinX = region.Min.X
	fp.regionMinY = region.Min.Y
	fp.regionMaxY = region.Max.Y
	fp.minTileRow = minRow
	fp.rowCount = rowCount
	if minCol < 0 {
		minCol = 0
	}
	if maxCol >= totalCols {
		maxCol = totalCols - 1
	}
	colCount := maxCol - minCol + 1
	if totalCols >= 4 && colCount >= 4 && len(edges) >= 128 && rowCount*colCount <= flatPath2DMaxTile {
		fp.minTileCol = minCol
		fp.colCount = colCount
		fp.useTileX = true
		nTiles := rowCount * colCount
		lwCols := colCount + 1
		lwTiles := rowCount * lwCols
		lwNeed := lwTiles * tileSize
		if cap(fp.rowOff) < nTiles+1 {
			fp.rowOff = make([]int32, nTiles+1)
		} else {
			fp.rowOff = fp.rowOff[:nTiles+1]
			clear(fp.rowOff)
		}
		rowOff := fp.rowOff
		if cap(fp.leftWinding) < lwNeed {
			fp.leftWinding = make([]int32, lwNeed)
		} else {
			fp.leftWinding = fp.leftWinding[:lwNeed]
			clear(fp.leftWinding)
		}
		lw := fp.leftWinding
		if cap(fp.hasLeft) < lwTiles {
			fp.hasLeft = make([]bool, lwTiles)
		} else {
			fp.hasLeft = fp.hasLeft[:lwTiles]
			clear(fp.hasLeft)
		}
		spans := fp.spanBuf[:0]
		if cap(spans) < len(edges) {
			spans = make([]flatEdgeRowSpan, 0, len(edges))
		}
		var totalRefs int64
		for idx, e := range edges {
			if ctx != nil && idx&255 == 0 {
				if err := ctx.Err(); err != nil {
					fp.spanBuf = spans
					return fail(err)
				}
			}
			er := edgeRanges[idx]
			r0, r1 := int(er[0]), int(er[1])
			dir := int32(1)
			x0, y0, x1, y1 := e.x0, e.y0, e.x1, e.y1
			if y0 > y1 {
				x0, y0, x1, y1 = x1, y1, x0, y0
				dir = -1
			}
			dxdy := (x1 - x0) / (y1 - y0)
			for row := r0; row <= r1; row++ {
				rowY0 := minYf + float64(row*tileSize)
				rowY1 := min(maxYf, rowY0+float64(tileSize))
				sy0, sx0 := y0, x0
				sy1, sx1 := y1, x1
				if sy0 < rowY0 {
					sx0 += (rowY0 - sy0) * dxdy
					sy0 = rowY0
				}
				if sy1 > rowY1 {
					sx1 -= (sy1 - rowY1) * dxdy
					sy1 = rowY1
				}
				if sy1 <= sy0 {
					continue
				}
				exMin, exMax := sx0, sx1
				if exMin > exMax {
					exMin, exMax = exMax, exMin
				}
				firstLeftCol := int(math.Ceil((exMax - minXf) * invTileSize))
				if firstLeftCol < 0 {
					firstLeftCol = 0
				}
				c0 := int(math.Floor((exMin - minXf) * invTileSize))
				c1 := firstLeftCol - 1
				if c0 < minCol {
					c0 = minCol
				}
				if c1 > maxCol {
					c1 = maxCol
				}
				relRow := row - minRow
				rowBase := relRow * colCount
				if c0 <= c1 {
					rc0 := c0 - minCol
					rc1 := c1 - minCol
					addRefs := int64(rc1 - rc0 + 1)
					if totalRefs > math.MaxInt32-addRefs {
						fp.spanBuf = spans
						return fail(ErrInvalid)
					}
					spans = append(spans, flatEdgeRowSpan{
						edgeIdx: int32(idx),
						rowBase: int32(rowBase),
						c0:      int32(rc0),
						c1:      int32(rc1),
					})
					for rc := rc0; rc <= rc1; rc++ {
						rowOff[rowBase+rc+1]++
					}
					totalRefs += addRefs
				}
				if firstLeftCol <= maxCol+1 {
					startRelCol := firstLeftCol - minCol
					if startRelCol < 0 {
						startRelCol = 0
					}
					fy0 := fastRoundInt64((sy0 - rowY0) * aaScale)
					fy1 := fastRoundInt64((sy1 - rowY0) * aaScale)
					if fy0 != fy1 {
						ey0 := int(fy0 >> aaShift)
						ey1 := int((fy1 - 1) >> aaShift)
						rowH := int(rowY1 - rowY0)
						if ey0 < 0 {
							ey0 = 0
						}
						if ey1 >= rowH {
							ey1 = rowH - 1
						}
						if ey0 <= ey1 {
							base := (relRow*lwCols + startRelCol) * tileSize
							if ey0 == ey1 {
								lw[base+ey0] += int32(fy1-fy0) * dir
							} else {
								lw[base+ey0] += int32((int64(ey0+1)<<aaShift)-fy0) * dir
								fullCov := int32(aaScale) * dir
								for py := ey0 + 1; py < ey1; py++ {
									lw[base+py] += fullCov
								}
								lw[base+ey1] += int32(fy1-(int64(ey1)<<aaShift)) * dir
							}
						}
					}
				}
			}
		}
		fp.spanBuf = spans
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				return fail(err)
			}
		}
		if totalRefs < 0 || totalRefs > math.MaxInt32 || uint64(totalRefs) > surfaceMaxAllocBytes/4 {
			return fail(ErrInvalid)
		}
		for relRow := range rowCount {
			lwRowBase := relRow * lwCols
			for relCol := range lwCols {
				lwIdx := lwRowBase + relCol
				curBase := lwIdx * tileSize
				nonZero := false
				if relCol == 0 {
					for py := range tileSize {
						if lw[curBase+py] != 0 {
							nonZero = true
							break
						}
					}
				} else {
					prevBase := (lwIdx - 1) * tileSize
					for py := range tileSize {
						v := lw[curBase+py] + lw[prevBase+py]
						lw[curBase+py] = v
						if v != 0 {
							nonZero = true
						}
					}
				}
				fp.hasLeft[lwIdx] = nonZero
			}
		}
		for i := 1; i <= nTiles; i++ {
			rowOff[i] += rowOff[i-1]
		}
		if cap(fp.edgeIdx) < int(totalRefs) {
			fp.edgeIdx = make([]int32, int(totalRefs))
		} else {
			fp.edgeIdx = fp.edgeIdx[:int(totalRefs)]
		}
		edgeIdx := fp.edgeIdx
		var stackPos [256]int32
		var writePos []int32
		if nTiles <= len(stackPos) {
			writePos = stackPos[:nTiles]
		} else {
			if cap(fp.writePos) < nTiles {
				fp.writePos = make([]int32, nTiles)
			}
			writePos = fp.writePos[:nTiles]
		}
		copy(writePos, rowOff[:nTiles])
		for _, sp := range spans {
			for rc := sp.c0; rc <= sp.c1; rc++ {
				bucket := sp.rowBase + rc
				edgeIdx[writePos[bucket]] = sp.edgeIdx
				writePos[bucket]++
			}
		}
		return fp, nil
	}
	fp.useTileX = false
	if cap(fp.rowOff) < rowCount+1 {
		fp.rowOff = make([]int32, rowCount+1)
	} else {
		fp.rowOff = fp.rowOff[:rowCount+1]
		clear(fp.rowOff)
	}
	rowOff := fp.rowOff
	var totalRefs int64
	for i := range edges {
		if ctx != nil && i&255 == 0 {
			if err := ctx.Err(); err != nil {
				return fail(err)
			}
		}
		er := edgeRanges[i]
		r0, r1 := int(er[0]), int(er[1])
		addRefs := int64(r1 - r0 + 1)
		if totalRefs > math.MaxInt32-addRefs {
			return fail(ErrInvalid)
		}
		for row := r0; row <= r1; row++ {
			rowOff[row-minRow+1]++
		}
		totalRefs += addRefs
	}
	if totalRefs < 0 || totalRefs > math.MaxInt32 || uint64(totalRefs) > surfaceMaxAllocBytes/4 {
		return fail(ErrInvalid)
	}
	for i := 1; i <= rowCount; i++ {
		rowOff[i] += rowOff[i-1]
	}
	if cap(fp.edgeIdx) < int(totalRefs) {
		fp.edgeIdx = make([]int32, int(totalRefs))
	} else {
		fp.edgeIdx = fp.edgeIdx[:int(totalRefs)]
	}
	edgeIdx := fp.edgeIdx
	var stackPos [64]int32
	var writePos []int32
	if rowCount <= len(stackPos) {
		writePos = stackPos[:rowCount]
	} else {
		if cap(fp.writePos) < rowCount {
			fp.writePos = make([]int32, rowCount)
		}
		writePos = fp.writePos[:rowCount]
	}
	copy(writePos, rowOff[:rowCount])
	for idx := range edges {
		er := edgeRanges[idx]
		r0, r1 := int(er[0]), int(er[1])
		for row := r0; row <= r1; row++ {
			bucket := row - minRow
			edgeIdx[writePos[bucket]] = int32(idx)
			writePos[bucket]++
		}
	}
	return fp, nil
}

// writeAlphaMaskSpan 通过SIMD或纯Go回退将单条覆盖率跨度写入Alpha8掩码行（可选与前序掩码按div255相乘）
// 入参: dstRow 目标掩码行切片, prevRow 可选前序掩码行切片, lx0 起始相对X, lx1 结束相对X, cov 覆盖率
func writeAlphaMaskSpan(dstRow, prevRow []byte, lx0, lx1 int, cov uint8) {
	if prevRow == nil {
		simdWriteAlphaMaskFill(dstRow[lx0:lx1], cov)
		return
	}
	if cov == 255 {
		copy(dstRow[lx0:lx1], prevRow[lx0:lx1])
		return
	}
	simdWriteAlphaMaskMul(dstRow[lx0:lx1], prevRow[lx0:lx1], cov)
}

// blendSolidNormalSpanRGBA8 对无裁剪掩码的常规SourceOver纯色跨度执行零分支快速直写或SWAR混合
// 入参: rowBase 对齐至clip.Min.X的目标行切片, x0 相对起始X, x1 相对结束X, px 预乘纯色, px32 小端打包纯色, opaque 源是否全不透明, cov 覆盖率[1..255]
func blendSolidNormalSpanRGBA8(rowBase []byte, x0, x1 int, px color.RGBA, px32 uint32, opaque bool, cov uint8) {
	cnt := x1 - x0
	off := x0 * 4
	if cov == 255 && opaque {
		if cnt == 1 {
			binary.LittleEndian.PutUint32(rowBase[off:], px32)
			return
		}
		simdFillSolid32(rowBase[off:], px32, cnt)
		return
	}
	if cnt == 1 {
		var cr, cg, cb, ca uint32
		if cov == 255 {
			cr, cg, cb, ca = uint32(px.R), uint32(px.G), uint32(px.B), uint32(px.A)
		} else {
			c := uint32(cov)
			cr = div255(uint32(px.R) * c)
			cg = div255(uint32(px.G) * c)
			cb = div255(uint32(px.B) * c)
			ca = div255(uint32(px.A) * c)
		}
		if ca == 0 {
			return
		}
		inv := 255 - ca
		dst := rowBase[off:]
		if cr <= ca && cg <= ca && cb <= ca {
			d := binary.LittleEndian.Uint32(dst)
			rb := (d&0x00FF00FF)*inv + 0x00800080
			rb = ((rb + ((rb >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF
			ga := ((d>>8)&0x00FF00FF)*inv + 0x00800080
			ga = ((ga + ((ga >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF
			binary.LittleEndian.PutUint32(dst, ((cr|cb<<16)+rb)|(((cg|ca<<16)+ga)<<8))
			return
		}
		dst[0] = uint8(min(255, cr+div255(uint32(dst[0])*inv)))
		dst[1] = uint8(min(255, cg+div255(uint32(dst[1])*inv)))
		dst[2] = uint8(min(255, cb+div255(uint32(dst[2])*inv)))
		dst[3] = uint8(min(255, ca+div255(uint32(dst[3])*inv)))
		return
	}
	blendSolidSpanRGBA8(rowBase[off:], px.R, px.G, px.B, px.A, cov, cnt)
}

// blendSolidClippedSpanRGBA8 将纯色预乘RGBA8跨度结合可选裁剪掩码（64-bit SWAR跳过全0与合并全255）及混合模式写入目标行
// 入参: rowData 目标行字节切片, px 预乘RGBA8像素, blend 混合模式, origin 目标原点, tileRect 瓦片矩形, tw 瓦片宽度, clipMask 可选裁剪掩码, y 设备行Y, x0 起始X, x1 结束X, cov 覆盖率
func blendSolidClippedSpanRGBA8(rowData []byte, px color.RGBA, blend BlendMode, origin image.Point, tileRect image.Rectangle, tw int, clipMask []byte, y, x0, x1 int, cov uint8) {
	if cov == 0 || x0 >= x1 {
		return
	}
	if clipMask == nil && blend == BlendNormal {
		off := (x0 - origin.X) * 4
		if x1-x0 == 1 {
			blendPixelRGBA8(rowData[off:], px.R, px.G, px.B, px.A, cov, BlendNormal)
			return
		}
		blendSolidSpanRGBA8(rowData[off:], px.R, px.G, px.B, px.A, cov, x1-x0)
		return
	}
	mRow := (y - tileRect.Min.Y) * tw
	if clipMask != nil && blend == BlendNormal {
		maskRow := clipMask[mRow : mRow+tw]
		lx := x0 - tileRect.Min.X
		lxEnd := x1 - tileRect.Min.X
		dOff := tileRect.Min.X - origin.X
		for lx < lxEnd {
			for lx+8 <= lxEnd && binary.LittleEndian.Uint64(maskRow[lx:]) == 0 {
				lx += 8
			}
			for lx < lxEnd && maskRow[lx] == 0 {
				lx++
			}
			if lx >= lxEnd {
				break
			}
			mc := maskRow[lx]
			if mc == 255 {
				runStart := lx
				lx++
				for lx+8 <= lxEnd && binary.LittleEndian.Uint64(maskRow[lx:]) == ^uint64(0) {
					lx += 8
				}
				for lx < lxEnd && maskRow[lx] == 255 {
					lx++
				}
				blendSolidSpanRGBA8(rowData[(runStart+dOff)*4:], px.R, px.G, px.B, px.A, cov, lx-runStart)
				continue
			}
			c := uint8(div255(uint32(cov) * uint32(mc)))
			if c != 0 {
				blendPixelRGBA8(rowData[(lx+dOff)*4:], px.R, px.G, px.B, px.A, c, BlendNormal)
			}
			lx++
		}
		return
	}
	fastSolidMode := blend == BlendMultiply || blend == BlendScreen || blend == BlendDarken || blend == BlendLighten
	if clipMask == nil {
		if fastSolidMode {
			blendSolidSpanRGBA8Mode(rowData[(x0-origin.X)*4:], px.R, px.G, px.B, px.A, cov, x1-x0, blend)
			return
		}
		for x := x0; x < x1; x++ {
			blendPixelRGBA8(rowData[(x-origin.X)*4:], px.R, px.G, px.B, px.A, cov, blend)
		}
		return
	}
	maskRow := clipMask[mRow : mRow+tw]
	lx := x0 - tileRect.Min.X
	lxEnd := x1 - tileRect.Min.X
	dOff := tileRect.Min.X - origin.X
	for lx < lxEnd {
		for lx+8 <= lxEnd && binary.LittleEndian.Uint64(maskRow[lx:]) == 0 {
			lx += 8
		}
		for lx < lxEnd && maskRow[lx] == 0 {
			lx++
		}
		if lx >= lxEnd {
			break
		}
		mc := maskRow[lx]
		if fastSolidMode && mc == 255 {
			runStart := lx
			lx++
			for lx+8 <= lxEnd && binary.LittleEndian.Uint64(maskRow[lx:]) == ^uint64(0) {
				lx += 8
			}
			for lx < lxEnd && maskRow[lx] == 255 {
				lx++
			}
			blendSolidSpanRGBA8Mode(rowData[(runStart+dOff)*4:], px.R, px.G, px.B, px.A, cov, lx-runStart, blend)
			continue
		}
		c := uint8(div255(uint32(cov) * uint32(mc)))
		if c != 0 {
			blendPixelRGBA8(rowData[(lx+dOff)*4:], px.R, px.G, px.B, px.A, c, blend)
		}
		lx++
	}
}

// sortAACells 对单行单元格按X坐标执行低开销插入排序或Ciura步长希尔排序
// 入参: cells 待排序单元格切片
func sortAACells(cells []aaCell) {
	n := len(cells)
	if n <= 1 {
		return
	}
	if n <= 32 {
		for i := 1; i < n; i++ {
			v := cells[i]
			j := i - 1
			for j >= 0 && cells[j].x > v.x {
				cells[j+1] = cells[j]
				j--
			}
			cells[j+1] = v
		}
		return
	}
	for _, gap := range ciuraGaps {
		if gap >= n {
			continue
		}
		for i := gap; i < n; i++ {
			v := cells[i]
			j := i
			for j >= gap && cells[j-gap].x > v.x {
				cells[j] = cells[j-gap]
				j -= gap
			}
			cells[j] = v
		}
	}
}

// fastRoundInt64 对有界浮点值执行远离零快速四舍五入为int64
// 入参: v 有界浮点数
// 返回: int64 舍入整数
func fastRoundInt64(v float64) int64 {
	if v >= 0 {
		return int64(v + 0.5)
	}
	return int64(v - 0.5)
}

// calcCoverage 将累计定点面积按非零或奇偶规则以半步四舍五入映射为[0..255]抗锯齿覆盖率
// 入参: area 累计面积（满像素对应2*256*256=131072）, rule 填充规则
// 返回: uint8 抗锯齿覆盖率
func calcCoverage(area int32, rule FillRule) uint8 {
	if area < 0 {
		area = -area
	}
	cov := (area + (1 << aaShift)) >> (aaShift + 1)
	if rule == FillEvenOdd {
		cov &= 511
		if cov > 256 {
			cov = 512 - cov
		}
	}
	if cov >= 256 {
		return 255
	}
	return uint8(cov)
}

// edgeRowFirstCol 按与2D分桶相同的浮点行裁剪公式计算边在指定瓦片行内命中的最左列号
// 入参: e 展平边, rowY0 瓦片行顶Y, rowY1 瓦片行底Y, minXf 区域最小X, minCol 最小列号
// 返回: int 命中首列号
func edgeRowFirstCol(e flatEdge, rowY0, rowY1, minXf float64, minCol int) int {
	x0, y0, x1, y1 := e.x0, e.y0, e.x1, e.y1
	if y0 > y1 {
		x0, y0, x1, y1 = x1, y1, x0, y0
	}
	dxdy := (x1 - x0) / (y1 - y0)
	sx0, sx1 := x0, x1
	if y0 < rowY0 {
		sx0 += (rowY0 - y0) * dxdy
	}
	if y1 > rowY1 {
		sx1 -= (y1 - rowY1) * dxdy
	}
	exMin := min(sx0, sx1)
	c0 := int(math.Floor((exMin - minXf) * (1.0 / float64(tileSize))))
	if c0 < minCol {
		return minCol
	}
	return c0
}

// clearDenseActive 仅清零上次光栅化触及的每行[rowMinX,rowMaxX]活跃像素区间
func (r *analyticRasterizer) clearDenseActive() {
	w := r.denseW
	if r.denseBit {
		for row := r.minY; row < r.maxY; row++ {
			m0 := r.rowMask[row][0]
			m1 := r.rowMask[row][1]
			if m0|m1 == 0 {
				continue
			}
			base := row * w
			for m0 != 0 {
				x := bits.TrailingZeros64(m0)
				m0 &= m0 - 1
				r.denseCells[base+x] = denseCell{}
			}
			for m1 != 0 {
				x := 64 + bits.TrailingZeros64(m1)
				m1 &= m1 - 1
				r.denseCells[base+x] = denseCell{}
			}
			r.rowMask[row][0] = 0
			r.rowMask[row][1] = 0
		}
		return
	}
	for row := r.minY; row < r.maxY; row++ {
		lo := int(r.rowMinX[row])
		hi := int(r.rowMaxX[row])
		if lo <= hi {
			base := row * w
			clear(r.denseCells[base+lo : base+hi+1])
			r.rowMinX[row] = math.MaxInt32
			r.rowMaxX[row] = -1
		}
	}
}

// reset 重置光栅器至新的像素裁剪区域并仅清空上次脏活跃跨度
// 入参: clip 目标裁剪矩形
func (r *analyticRasterizer) reset(clip image.Rectangle) {
	if r.dense {
		if r.minY < r.maxY {
			r.clearDenseActive()
		}
	} else {
		for _, row := range r.activeRows {
			if int(row) < len(r.rowHead) {
				r.rowHead[row] = -1
			}
		}
		r.activeRows = r.activeRows[:0]
		r.cells = r.cells[:0]
	}
	r.clip = clip
	w, h := clip.Dx(), clip.Dy()
	if w < 0 {
		w = 0
	}
	if h < 0 {
		h = 0
	}
	if w > 0 && h > 0 && w*h <= denseMaxPixels {
		r.dense = true
		r.denseW = w
		r.denseBit = w <= tileSize && h <= tileSize
		need := w * h
		if len(r.denseCells) < need {
			if cap(r.denseCells) >= need {
				r.denseCells = r.denseCells[:need]
			} else {
				r.denseCells = make([]denseCell, need)
			}
		}
		if !r.denseBit && len(r.rowMinX) < h {
			oldLen := len(r.rowMinX)
			r.rowMinX = append(r.rowMinX, make([]int32, h-oldLen)...)
			r.rowMaxX = append(r.rowMaxX, make([]int32, h-oldLen)...)
			for i := oldLen; i < h; i++ {
				r.rowMinX[i] = math.MaxInt32
				r.rowMaxX[i] = -1
			}
		}
	} else {
		r.dense = false
		r.denseBit = false
		r.denseW = 0
		if h > 0 {
			if cap(r.cells) == 0 {
				r.cells = make([]aaCell, 0, 256)
			}
			if cap(r.activeRows) == 0 {
				r.activeRows = make([]int32, 0, 32)
			}
			if cap(r.rowCells) == 0 {
				r.rowCells = make([]aaCell, 0, 32)
			}
		}
		if len(r.rowHead) < h {
			oldLen := len(r.rowHead)
			r.rowHead = append(r.rowHead, make([]int32, h-oldLen)...)
			for i := oldLen; i < h; i++ {
				r.rowHead[i] = -1
			}
		}
	}
	r.minY = h
	r.maxY = 0
}

// addPath 将变换后的矢量路径按容差离散并输入解析面积光栅器
// 入参: path 源路径, m 变换矩阵, tol 设备像素容差
func (r *analyticRasterizer) addPath(path Path, m Matrix, tol float64) {
	if path.Empty() || r.clip.Empty() || !m.Finite() {
		return
	}
	if tol <= 0 {
		tol = 0.25
	}
	d := path.data
	verbs, pts, weights := d.verbs, d.points, d.weights
	var cur, start, srcCur, srcStart Point
	hasOpen := false
	if m.IsAffine() {
		m0, m1, m2, m3, m4, m5 := m[0], m[1], m[2], m[3], m[4], m[5]
		pi, wi := 0, 0
		for _, v := range verbs {
			switch v {
			case VerbMove:
				if hasOpen && cur != start {
					r.addLine(cur, start)
				}
				p0 := pts[pi]
				pi++
				tp := Point{X: m0*p0.X + m1*p0.Y + m2, Y: m3*p0.X + m4*p0.Y + m5}
				cur, start, hasOpen = tp, tp, true
			case VerbLine:
				p0 := pts[pi]
				pi++
				tp := Point{X: m0*p0.X + m1*p0.Y + m2, Y: m3*p0.X + m4*p0.Y + m5}
				if !hasOpen {
					cur, start, hasOpen = tp, tp, true
				} else {
					r.addLine(cur, tp)
					cur = tp
				}
			case VerbQuad:
				q0, q1 := pts[pi], pts[pi+1]
				pi += 2
				p1 := Point{X: m0*q0.X + m1*q0.Y + m2, Y: m3*q0.X + m4*q0.Y + m5}
				p2 := Point{X: m0*q1.X + m1*q1.Y + m2, Y: m3*q1.X + m4*q1.Y + m5}
				r.addQuad(cur, p1, p2, tol)
				cur = p2
			case VerbCubic:
				q0, q1, q2 := pts[pi], pts[pi+1], pts[pi+2]
				pi += 3
				p1 := Point{X: m0*q0.X + m1*q0.Y + m2, Y: m3*q0.X + m4*q0.Y + m5}
				p2 := Point{X: m0*q1.X + m1*q1.Y + m2, Y: m3*q1.X + m4*q1.Y + m5}
				p3 := Point{X: m0*q2.X + m1*q2.Y + m2, Y: m3*q2.X + m4*q2.Y + m5}
				r.addCubic(cur, p1, p2, p3, tol)
				cur = p3
			case VerbConic:
				q0, q1 := pts[pi], pts[pi+1]
				w := weights[wi]
				pi += 2
				wi++
				p1 := Point{X: m0*q0.X + m1*q0.Y + m2, Y: m3*q0.X + m4*q0.Y + m5}
				p2 := Point{X: m0*q1.X + m1*q1.Y + m2, Y: m3*q1.X + m4*q1.Y + m5}
				prev := cur
				FlattenConic(cur, p1, p2, w, tol, func(next Point) {
					r.addLine(prev, next)
					prev = next
				})
				cur = p2
			case VerbClose:
				if hasOpen && cur != start {
					r.addLine(cur, start)
				}
				cur, hasOpen = start, false
			}
		}
		if hasOpen && cur != start {
			r.addLine(cur, start)
		}
		return
	}
	invTol := tol / max(m.MaxScale(), 1e-6)
	pi, wi := 0, 0
	for _, v := range verbs {
		switch v {
		case VerbMove:
			if hasOpen && cur != start {
				r.addLine(cur, start)
			}
			p0 := pts[pi]
			pi++
			tp := m.TransformPoint(p0)
			cur, start, srcCur, srcStart, hasOpen = tp, tp, p0, p0, true
		case VerbLine:
			p0 := pts[pi]
			pi++
			tp := m.TransformPoint(p0)
			if !hasOpen {
				cur, start, srcCur, srcStart, hasOpen = tp, tp, p0, p0, true
			} else {
				r.addLine(cur, tp)
				cur, srcCur = tp, p0
			}
		case VerbQuad:
			q0, q1 := pts[pi], pts[pi+1]
			pi += 2
			prev := cur
			FlattenQuad(srcCur, q0, q1, invTol, func(next Point) {
				tp := m.TransformPoint(next)
				r.addLine(prev, tp)
				prev = tp
			})
			cur, srcCur = prev, q1
		case VerbCubic:
			q0, q1, q2 := pts[pi], pts[pi+1], pts[pi+2]
			pi += 3
			prev := cur
			FlattenCubic(srcCur, q0, q1, q2, invTol, func(next Point) {
				tp := m.TransformPoint(next)
				r.addLine(prev, tp)
				prev = tp
			})
			cur, srcCur = prev, q2
		case VerbConic:
			q0, q1 := pts[pi], pts[pi+1]
			w := weights[wi]
			pi += 2
			wi++
			prev := cur
			FlattenConic(srcCur, q0, q1, w, invTol, func(next Point) {
				tp := m.TransformPoint(next)
				r.addLine(prev, tp)
				prev = tp
			})
			cur, srcCur = prev, q1
		case VerbClose:
			if hasOpen && cur != start {
				r.addLine(cur, start)
			}
			cur, srcCur, hasOpen = start, srcStart, false
		}
	}
	if hasOpen && cur != start {
		r.addLine(cur, start)
	}
}

// addQuad 内联零Sqrt分段与分段重锚定前向差分将二次贝塞尔直接离散写入光栅器，消除闭包开销
// 入参: p0 起点, p1 控制点, p2 终点, tol 弦高容差
func (r *analyticRasterizer) addQuad(p0, p1, p2 Point, tol float64) {
	ax := p0.X - 2*p1.X + p2.X
	ay := p0.Y - 2*p1.Y + p2.Y
	n := quadFlatSteps(ax*ax+ay*ay, tol)
	if n <= 1 {
		r.addLine(p0, p2)
		return
	}
	if n > bezierFwdDiffMaxSteps {
		prev := p0
		subdivideQuadExact(p0, p1, p2, tol*tol*16, 0, func(next Point) {
			r.addLine(prev, next)
			prev = next
		})
		return
	}
	dt := 1.0 / float64(n)
	dt2 := dt * dt
	bx := 2 * (p1.X - p0.X)
	by := 2 * (p1.Y - p0.Y)
	x, y := p0.X, p0.Y
	dx := bx*dt + ax*dt2
	dy := by*dt + ay*dt2
	ddx := 2 * ax * dt2
	ddy := 2 * ay * dt2
	prev := p0
	for i := 1; i < n; i++ {
		if i&31 == 0 {
			t := float64(i) * dt
			u := 1 - t
			x = u*u*p0.X + 2*u*t*p1.X + t*t*p2.X
			y = u*u*p0.Y + 2*u*t*p1.Y + t*t*p2.Y
			dx = (bx+2*ax*t)*dt + ax*dt2
			dy = (by+2*ay*t)*dt + ay*dt2
		} else {
			x += dx
			y += dy
			dx += ddx
			dy += ddy
		}
		next := Point{X: x, Y: y}
		r.addLine(prev, next)
		prev = next
	}
	r.addLine(prev, p2)
}

// addCubic 内联零Sqrt分段与分段重锚定前向差分将三次贝塞尔直接离散写入光栅器，消除闭包开销
// 入参: p0 起点, p1 控制点1, p2 控制点2, p3 终点, tol 弦高容差
func (r *analyticRasterizer) addCubic(p0, p1, p2, p3 Point, tol float64) {
	d1x := p0.X - 2*p1.X + p2.X
	d1y := p0.Y - 2*p1.Y + p2.Y
	d2x := p1.X - 2*p2.X + p3.X
	d2y := p1.Y - 2*p2.Y + p3.Y
	n := cubicFlatSteps(max(d1x*d1x+d1y*d1y, d2x*d2x+d2y*d2y), tol)
	if n <= 1 {
		r.addLine(p0, p3)
		return
	}
	if n > bezierFwdDiffMaxSteps {
		prev := p0
		thresh := tol * (4.0 / 3.0)
		subdivideCubicExact(p0, p1, p2, p3, thresh*thresh, 0, func(next Point) {
			r.addLine(prev, next)
			prev = next
		})
		return
	}
	dt := 1.0 / float64(n)
	dt2 := dt * dt
	dt3 := dt2 * dt
	ax := -p0.X + 3*p1.X - 3*p2.X + p3.X
	ay := -p0.Y + 3*p1.Y - 3*p2.Y + p3.Y
	bx := 3 * d1x
	by := 3 * d1y
	cx := 3 * (p1.X - p0.X)
	cy := 3 * (p1.Y - p0.Y)
	x, y := p0.X, p0.Y
	dx := ax*dt3 + bx*dt2 + cx*dt
	dy := ay*dt3 + by*dt2 + cy*dt
	dddx := 6 * ax * dt3
	dddy := 6 * ay * dt3
	ddx := dddx + 2*bx*dt2
	ddy := dddy + 2*by*dt2
	prev := p0
	for i := 1; i < n; i++ {
		if i&31 == 0 {
			t := float64(i) * dt
			u := 1 - t
			uu, tt := u*u, t*t
			x = uu*u*p0.X + 3*uu*t*p1.X + 3*u*tt*p2.X + tt*t*p3.X
			y = uu*u*p0.Y + 3*uu*t*p1.Y + 3*u*tt*p2.Y + tt*t*p3.Y
			dx = (3*ax*tt+2*bx*t+cx)*dt + (3*ax*t+bx)*dt2 + ax*dt3
			dy = (3*ay*tt+2*by*t+cy)*dt + (3*ay*t+by)*dt2 + ay*dt3
			ddx = (6*ax*t+2*bx)*dt2 + dddx
			ddy = (6*ay*t+2*by)*dt2 + dddy
		} else {
			x += dx
			y += dy
			dx += ddx
			dy += ddy
			ddx += dddx
			ddy += dddy
		}
		next := Point{X: x, Y: y}
		r.addLine(prev, next)
		prev = next
	}
	r.addLine(prev, p3)
}

// addFlatPathRow 将帧级预展平边表中命中当前瓦片行（及2D网格瓦片列与左侧绕数前缀）的边直接送入解析光栅器
// 入参: fp 帧级分桶边表, tileRow 当前瓦片行号
func (r *analyticRasterizer) addFlatPathRow(fp *compiledFlatPath, tileRow int) {
	if fp == nil || r.clip.Empty() {
		return
	}
	rel := tileRow - fp.minTileRow
	if rel < 0 || rel >= fp.rowCount {
		return
	}
	edges := fp.edges
	if fp.useTileX {
		rowY0 := fp.regionMinY + tileRow*tileSize
		if r.clip.Min.X >= fp.regionMinX && r.clip.Min.Y >= rowY0 && r.clip.Max.Y <= rowY0+tileSize {
			col0 := (r.clip.Min.X - fp.regionMinX) / tileSize
			col1 := (r.clip.Max.X - 1 - fp.regionMinX) / tileSize
			relCol0 := col0 - fp.minTileCol
			relCol1 := col1 - fp.minTileCol
			if relCol1 < 0 {
				return
			}
			yOff := r.clip.Min.Y - rowY0
			clipH := r.clip.Dy()
			lwCols := fp.colCount + 1
			if relCol0 >= fp.colCount {
				lwIdx := rel*lwCols + fp.colCount
				if fp.hasLeft[lwIdx] {
					lw := fp.leftWinding[lwIdx*tileSize+yOff : lwIdx*tileSize+yOff+clipH]
					for py, cov := range lw {
						if cov != 0 {
							if py < r.minY {
								r.minY = py
							}
							if py+1 > r.maxY {
								r.maxY = py + 1
							}
							r.addCell(py, 0, cov, 0)
						}
					}
				}
				return
			}
			if relCol0 >= 0 {
				lwIdx := rel*lwCols + relCol0
				if fp.hasLeft[lwIdx] {
					lw := fp.leftWinding[lwIdx*tileSize+yOff : lwIdx*tileSize+yOff+clipH]
					for py, cov := range lw {
						if cov != 0 {
							if py < r.minY {
								r.minY = py
							}
							if py+1 > r.maxY {
								r.maxY = py + 1
							}
							r.addCell(py, 0, cov, 0)
						}
					}
				}
			}
			rc0 := max(0, relCol0)
			rc1 := min(fp.colCount-1, relCol1)
			rowBase := rel * fp.colCount
			if rc0 == rc1 {
				tileIdx := rowBase + rc0
				for _, idx := range fp.edgeIdx[fp.rowOff[tileIdx]:fp.rowOff[tileIdx+1]] {
					e := edges[idx]
					r.addLine(Point{X: e.x0, Y: e.y0}, Point{X: e.x1, Y: e.y1})
				}
				return
			}
			rowY0F := float64(rowY0)
			rowY1F := min(float64(fp.regionMaxY), rowY0F+float64(tileSize))
			minXf := float64(fp.regionMinX)
			firstTile := rowBase + rc0
			for _, idx := range fp.edgeIdx[fp.rowOff[firstTile]:fp.rowOff[firstTile+1]] {
				e := edges[idx]
				r.addLine(Point{X: e.x0, Y: e.y0}, Point{X: e.x1, Y: e.y1})
			}
			for rc := rc0 + 1; rc <= rc1; rc++ {
				curCol := fp.minTileCol + rc
				colLeftX := minXf + float64(curCol*tileSize)
				tileIdx := rowBase + rc
				for _, idx := range fp.edgeIdx[fp.rowOff[tileIdx]:fp.rowOff[tileIdx+1]] {
					e := edges[idx]
					if e.x0 < colLeftX || e.x1 < colLeftX {
						if edgeRowFirstCol(e, rowY0F, rowY1F, minXf, fp.minTileCol) < curCol {
							continue
						}
					}
					r.addLine(Point{X: e.x0, Y: e.y0}, Point{X: e.x1, Y: e.y1})
				}
			}
			return
		}
		for _, e := range edges {
			r.addLine(Point{X: e.x0, Y: e.y0}, Point{X: e.x1, Y: e.y1})
		}
		return
	}
	indices := fp.edgeIdx[fp.rowOff[rel]:fp.rowOff[rel+1]]
	for _, idx := range indices {
		e := edges[idx]
		r.addLine(Point{X: e.x0, Y: e.y0}, Point{X: e.x1, Y: e.y1})
	}
}

// addLine 将单条浮点有向线段以无64位整数除法的单次倒数斜率DDA转换为256级亚像素精确面积与覆盖单元格
// 入参: p0 起点, p1 终点
func (r *analyticRasterizer) addLine(p0, p1 Point) {
	if p0.Y == p1.Y || !(math.Abs(p0.X)+math.Abs(p0.Y)+math.Abs(p1.X)+math.Abs(p1.Y) <= 1e15) {
		return
	}
	minYf := float64(r.clip.Min.Y)
	maxYf := float64(r.clip.Max.Y)
	if (p0.Y <= minYf && p1.Y <= minYf) || (p0.Y >= maxYf && p1.Y >= maxYf) {
		return
	}
	dir := int32(1)
	x0, y0, x1, y1 := p0.X, p0.Y, p1.X, p1.Y
	if y0 > y1 {
		x0, y0, x1, y1 = x1, y1, x0, y0
		dir = -1
	}
	if y0 < minYf || y1 > maxYf {
		dxdy := (x1 - x0) / (y1 - y0)
		if y0 < minYf {
			x0 += (minYf - y0) * dxdy
			y0 = minYf
		}
		if y1 > maxYf {
			x1 -= (y1 - maxYf) * dxdy
			y1 = maxYf
		}
	}
	if y1 <= y0 {
		return
	}
	maxXf := float64(r.clip.Max.X)
	if x0 >= maxXf && x1 >= maxXf {
		return
	}
	fy0 := fastRoundInt64((y0 - minYf) * aaScale)
	fy1 := fastRoundInt64((y1 - minYf) * aaScale)
	if fy0 == fy1 {
		return
	}
	ey0 := int(fy0 >> aaShift)
	ey1 := int((fy1 - 1) >> aaShift)
	h := r.clip.Dy()
	if ey0 < 0 {
		ey0 = 0
	}
	if ey1 >= h {
		ey1 = h - 1
	}
	if ey0 > ey1 {
		return
	}
	if ey0 < r.minY {
		r.minY = ey0
	}
	if ey1+1 > r.maxY {
		r.maxY = ey1 + 1
	}
	minXf := float64(r.clip.Min.X)
	if x0 <= minXf && x1 <= minXf {
		if ey0 == ey1 {
			r.addCell(ey0, 0, int32(fy1-fy0)*dir, 0)
			return
		}
		cov0 := int32((int64(ey0+1)<<aaShift)-fy0) * dir
		r.addCell(ey0, 0, cov0, 0)
		fullCov := int32(aaScale) * dir
		for row := ey0 + 1; row < ey1; row++ {
			r.addCell(row, 0, fullCov, 0)
		}
		cov1 := int32(fy1-(int64(ey1)<<aaShift)) * dir
		r.addCell(ey1, 0, cov1, 0)
		return
	}
	fx0 := fastRoundInt64((x0 - minXf) * aaScale)
	fx1 := fastRoundInt64((x1 - minXf) * aaScale)
	if fx0 == fx1 {
		w := int32(r.clip.Dx())
		ex64 := fx0 >> aaShift
		if ex64 >= int64(w) {
			return
		}
		var ex int32
		rx2 := int32(0)
		if ex64 < 0 {
			ex = 0
		} else {
			ex = int32(ex64)
			rx2 = int32(fx0&aaMask) * 2
		}
		if ey0 == ey1 {
			c := int32(fy1-fy0) * dir
			r.addCell(ey0, ex, c, c*rx2)
			return
		}
		cov0 := int32((int64(ey0+1)<<aaShift)-fy0) * dir
		r.addCell(ey0, ex, cov0, cov0*rx2)
		fullCov := int32(aaScale) * dir
		fullArea := fullCov * rx2
		if r.dense {
			idx := (ey0+1)*r.denseW + int(ex)
			if r.denseBit {
				word := uint(ex) >> 6
				bit := uint64(1) << (uint(ex) & 63)
				for row := ey0 + 1; row < ey1; row++ {
					r.denseCells[idx].cover += fullCov
					r.denseCells[idx].area += fullArea
					r.rowMask[row][word] |= bit
					idx += r.denseW
				}
			} else {
				for row := ey0 + 1; row < ey1; row++ {
					r.denseCells[idx].cover += fullCov
					r.denseCells[idx].area += fullArea
					if ex < r.rowMinX[row] {
						r.rowMinX[row] = ex
					}
					if ex > r.rowMaxX[row] {
						r.rowMaxX[row] = ex
					}
					idx += r.denseW
				}
			}
		} else {
			for row := ey0 + 1; row < ey1; row++ {
				r.addCellSparse(row, ex, fullCov, fullArea)
			}
		}
		cov1 := int32(fy1-(int64(ey1)<<aaShift)) * dir
		r.addCell(ey1, ex, cov1, cov1*rx2)
		return
	}
	if ey0 == ey1 {
		r.addScanlineSeg(ey0, fx0, fx1, int32(fy1-fy0)*dir)
		return
	}
	dxPerY := float64(fx1-fx0) / float64(fy1-fy0)
	first := (int64(ey0+1) << aaShift) - fy0
	curXf := float64(fx0) + dxPerY*float64(first)
	nextX := fastRoundInt64(curXf)
	r.addScanlineSeg(ey0, fx0, nextX, int32(first)*dir)
	curX := nextX
	if ey0+1 < ey1 {
		stepX := dxPerY * aaScale
		fullCov := int32(aaScale) * dir
		for row := ey0 + 1; row < ey1; row++ {
			curXf += stepX
			nextX = fastRoundInt64(curXf)
			r.addScanlineSeg(row, curX, nextX, fullCov)
			curX = nextX
		}
	}
	lastCov := int32(fy1-(int64(ey1)<<aaShift)) * dir
	r.addScanlineSeg(ey1, curX, fx1, lastCov)
}

// addScanlineSeg 使用纯整型32.32定点DDA递推与按denseBit/dense/sparse分离无分支去BCE分解单行覆盖单元格（零浮点ULP偏差）
// 入参: row 相对行索引, fx0 起始亚像素X, fx1 终止亚像素X, cover 带方向高度覆盖
func (r *analyticRasterizer) addScanlineSeg(row int, fx0, fx1 int64, cover int32) {
	if cover == 0 {
		return
	}
	w := int32(r.clip.Dx())
	if fx0 < 0 && fx1 < 0 {
		r.addCell(row, 0, cover, 0)
		return
	}
	maxFX := int64(w) << aaShift
	if fx0 >= maxFX && fx1 >= maxFX {
		return
	}
	ex0_64 := fx0 >> aaShift
	ex1_64 := fx1 >> aaShift
	if ex0_64 == ex1_64 {
		rx0 := int32(fx0 & aaMask)
		rx1 := int32(fx1 & aaMask)
		r.addCell(row, int32(ex0_64), cover, cover*(rx0+rx1))
		return
	}
	w64 := int64(w)
	var ex0, ex1 int32
	if ex0_64 < 0 {
		ex0 = -1
	} else if ex0_64 >= w64 {
		ex0 = w
	} else {
		ex0 = int32(ex0_64)
	}
	if ex1_64 < 0 {
		ex1 = -1
	} else if ex1_64 >= w64 {
		ex1 = w
	} else {
		ex1 = int32(ex1_64)
	}
	absCov := uint64(cover)
	dir := int32(1)
	if cover < 0 {
		absCov = uint64(-cover)
		dir = -1
	}
	var adx uint64
	if fx1 > fx0 {
		adx = uint64(fx1 - fx0)
	} else {
		adx = uint64(fx0 - fx1)
	}
	var stepCov32 uint64
	useLUT := absCov == aaScale && adx <= 1024
	if useLUT {
		stepCov32 = aaFullStepCov32LUT[adx]
	} else {
		stepCov32 = (absCov << (32 + aaShift)) / adx
	}
	curX := fx0
	curCov := int32(0)
	if r.denseBit {
		cellRow := r.denseCells[row*r.denseW : row*r.denseW+int(w)]
		maskRow := &r.rowMask[row]
		if fx0 < fx1 {
			var cov32 uint64
			if fx0 < 0 {
				cov32 = aaScaleCov32(uint64(-fx0), absCov, adx)
				leftCov := int32((cov32+(1<<31))>>32) * dir
				if leftCov != 0 {
					cellRow[0].cover += leftCov
					maskRow[0] |= 1
				}
				curX = 0
				curCov = leftCov
				ex0 = 0
				if ex1 == 0 {
					if segCov := cover - curCov; segCov != 0 {
						cellRow[0].cover += segCov
						cellRow[0].area += segCov * int32(fx1)
						maskRow[0] |= 1
					}
					return
				}
				cov32 += stepCov32
			} else {
				d0 := uint64((int64(ex0+1) << aaShift) - fx0)
				if useLUT {
					cov32 = d0 * aaFullCovPerX32LUT[adx]
				} else {
					cov32 = ((d0 * absCov) << 32) / adx
				}
			}
			endEx := ex1
			if endEx >= w {
				endEx = w - 1
			}
			for x := ex0; x <= endEx; x++ {
				var nextX int64
				var segCov int32
				if x == ex1 {
					nextX = fx1
					segCov = cover - curCov
				} else {
					nextX = int64(x+1) << aaShift
					tc := int32((cov32+(1<<31))>>32) * dir
					segCov = tc - curCov
					curCov = tc
					cov32 += stepCov32
				}
				if segCov != 0 {
					base := int64(x) << aaShift
					rx0 := int32(curX - base)
					rx1 := int32(nextX - base)
					cellRow[x].cover += segCov
					cellRow[x].area += segCov * (rx0 + rx1)
					maskRow[uint(x)>>6] |= uint64(1) << (uint(x) & 63)
				}
				curX = nextX
			}
			return
		}
		var cov32 uint64
		if fx0 >= maxFX {
			cov32 = aaScaleCov32(uint64(fx0-maxFX), absCov, adx)
			curX = maxFX
			curCov = int32((cov32+(1<<31))>>32) * dir
			ex0 = w - 1
			if ex1 == ex0 {
				if segCov := cover - curCov; segCov != 0 {
					base := int64(ex0) << aaShift
					cellRow[ex0].cover += segCov
					cellRow[ex0].area += segCov * (aaScale + int32(fx1-base))
					maskRow[uint(ex0)>>6] |= uint64(1) << (uint(ex0) & 63)
				}
				return
			}
			cov32 += stepCov32
		} else {
			d0 := uint64(fx0 - (int64(ex0) << aaShift))
			if useLUT {
				cov32 = d0 * aaFullCovPerX32LUT[adx]
			} else {
				cov32 = ((d0 * absCov) << 32) / adx
			}
		}
		endEx := ex1
		if endEx < 0 {
			endEx = 0
		}
		for x := ex0; x >= endEx; x-- {
			var nextX int64
			var segCov int32
			if x == ex1 {
				nextX = fx1
				segCov = cover - curCov
			} else {
				nextX = int64(x) << aaShift
				tc := int32((cov32+(1<<31))>>32) * dir
				segCov = tc - curCov
				curCov = tc
				cov32 += stepCov32
			}
			if segCov != 0 {
				base := int64(x) << aaShift
				rx0 := int32(curX - base)
				rx1 := int32(nextX - base)
				cellRow[x].cover += segCov
				cellRow[x].area += segCov * (rx0 + rx1)
				maskRow[uint(x)>>6] |= uint64(1) << (uint(x) & 63)
			}
			curX = nextX
		}
		if fx1 < 0 {
			if remCov := cover - curCov; remCov != 0 {
				cellRow[0].cover += remCov
				maskRow[0] |= 1
			}
		}
		return
	}
	if fx0 < fx1 {
		var cov32 uint64
		if fx0 < 0 {
			cov32 = aaScaleCov32(uint64(-fx0), absCov, adx)
			leftCov := int32((cov32+(1<<31))>>32) * dir
			if leftCov != 0 {
				r.addCell(row, 0, leftCov, 0)
			}
			curX = 0
			curCov = leftCov
			ex0 = 0
			if ex1 == 0 {
				if segCov := cover - curCov; segCov != 0 {
					r.addCell(row, 0, segCov, segCov*int32(fx1))
				}
				return
			}
			cov32 += stepCov32
		} else {
			d0 := uint64((int64(ex0+1) << aaShift) - fx0)
			if useLUT {
				cov32 = d0 * aaFullCovPerX32LUT[adx]
			} else {
				cov32 = ((d0 * absCov) << 32) / adx
			}
		}
		endEx := ex1
		if endEx >= w {
			endEx = w - 1
		}
		for x := ex0; x <= endEx; x++ {
			var nextX int64
			var segCov int32
			if x == ex1 {
				nextX = fx1
				segCov = cover - curCov
			} else {
				nextX = int64(x+1) << aaShift
				tc := int32((cov32+(1<<31))>>32) * dir
				segCov = tc - curCov
				curCov = tc
				cov32 += stepCov32
			}
			if segCov != 0 {
				base := int64(x) << aaShift
				rx0 := int32(curX - base)
				rx1 := int32(nextX - base)
				r.addCell(row, x, segCov, segCov*(rx0+rx1))
			}
			curX = nextX
		}
		return
	}
	var cov32 uint64
	if fx0 >= maxFX {
		cov32 = aaScaleCov32(uint64(fx0-maxFX), absCov, adx)
		curX = maxFX
		curCov = int32((cov32+(1<<31))>>32) * dir
		ex0 = w - 1
		if ex1 == ex0 {
			if segCov := cover - curCov; segCov != 0 {
				base := int64(ex0) << aaShift
				r.addCell(row, ex0, segCov, segCov*(aaScale+int32(fx1-base)))
			}
			return
		}
		cov32 += stepCov32
	} else {
		d0 := uint64(fx0 - (int64(ex0) << aaShift))
		if useLUT {
			cov32 = d0 * aaFullCovPerX32LUT[adx]
		} else {
			cov32 = ((d0 * absCov) << 32) / adx
		}
	}
	endEx := ex1
	if endEx < 0 {
		endEx = 0
	}
	for x := ex0; x >= endEx; x-- {
		var nextX int64
		var segCov int32
		if x == ex1 {
			nextX = fx1
			segCov = cover - curCov
		} else {
			nextX = int64(x) << aaShift
			tc := int32((cov32+(1<<31))>>32) * dir
			segCov = tc - curCov
			curCov = tc
			cov32 += stepCov32
		}
		if segCov != 0 {
			base := int64(x) << aaShift
			rx0 := int32(curX - base)
			rx1 := int32(nextX - base)
			r.addCell(row, x, segCov, segCov*(rx0+rx1))
		}
		curX = nextX
	}
	if fx1 < 0 {
		if rem := cover - curCov; rem != 0 {
			r.addCell(row, 0, rem, 0)
		}
	}
}

// addCellDenseBit 向128x128稠密位图模式累加单个像素面积与覆盖记录
// 入参: row 相对行号, x 相对像素X, cover 高度覆盖, area 二倍梯形面积
func (r *analyticRasterizer) addCellDenseBit(row int, x, cover, area int32) {
	idx := row*r.denseW + int(x)
	r.denseCells[idx].cover += cover
	r.denseCells[idx].area += area
	r.rowMask[row][uint(x)>>6] |= uint64(1) << (uint(x) & 63)
}

// addCellDense 向稠密数组区间模式累加单个像素面积与覆盖记录
// 入参: row 相对行号, x 相对像素X, cover 高度覆盖, area 二倍梯形面积
func (r *analyticRasterizer) addCellDense(row int, x, cover, area int32) {
	idx := row*r.denseW + int(x)
	r.denseCells[idx].cover += cover
	r.denseCells[idx].area += area
	if x < r.rowMinX[row] {
		r.rowMinX[row] = x
	}
	if x > r.rowMaxX[row] {
		r.rowMaxX[row] = x
	}
}

// addCellSparse 向稀疏链表模式累加单个像素面积与覆盖记录
// 入参: row 相对行号, x 相对像素X, cover 高度覆盖, area 二倍梯形面积
func (r *analyticRasterizer) addCellSparse(row int, x, cover, area int32) {
	head := r.rowHead[row]
	if head == -1 {
		r.activeRows = append(r.activeRows, int32(row))
	} else if r.cells[head].x == x {
		r.cells[head].cover += cover
		r.cells[head].area += area
		return
	}
	idx := int32(len(r.cells))
	r.cells = append(r.cells, aaCell{x: x, cover: cover, area: area, next: head})
	r.rowHead[row] = idx
}

// addCell 根据当前存储模式调度对应无分支单元格累加器
// 入参: row 相对行号, x 相对像素X, cover 高度覆盖, area 二倍梯形面积
func (r *analyticRasterizer) addCell(row int, x, cover, area int32) {
	if r.denseBit {
		r.addCellDenseBit(row, x, cover, area)
		return
	}
	if r.dense {
		r.addCellDense(row, x, cover, area)
		return
	}
	r.addCellSparse(row, x, cover, area)
}

// sweepSpans 零闭包扫描活跃行活跃区间并将覆盖率跨度追加输出至调用方复用切片，彻底消除闭包捕获堆逃逸
// 入参: rule 填充规则, dst 复用目标跨度切片
// 返回: []aaSpan 追加后的跨度切片
func (r *analyticRasterizer) sweepSpans(rule FillRule, dst []aaSpan) []aaSpan {
	if r.minY >= r.maxY {
		return dst
	}
	w := r.clip.Dx()
	minX := r.clip.Min.X
	minY := r.clip.Min.Y
	if r.dense {
		if r.denseBit {
			for row := r.minY; row < r.maxY; row++ {
				m0 := r.rowMask[row][0]
				m1 := r.rowMask[row][1]
				if m0|m1 == 0 {
					continue
				}
				base := row * w
				cellRow := r.denseCells[base : base+w]
				y := int32(minY + row)
				cover := int32(0)
				for m0 != 0 {
					x := bits.TrailingZeros64(m0)
					m0 &= m0 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m0 != 0 {
						spanEnd = bits.TrailingZeros64(m0)
					} else if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								dst = append(dst, aaSpan{y: y, x0: int32(minX + x), x1: int32(minX + spanEnd), cov: a})
								continue
							}
							dst = append(dst, aaSpan{y: y, x0: int32(minX + x), x1: int32(minX + x + 1), cov: a})
						}
						if spanA > 0 {
							dst = append(dst, aaSpan{y: y, x0: int32(minX + spanStart), x1: int32(minX + spanEnd), cov: spanA})
						}
					} else if a > 0 {
						dst = append(dst, aaSpan{y: y, x0: int32(minX + x), x1: int32(minX + x + 1), cov: a})
					}
				}
				for m1 != 0 {
					x := 64 + bits.TrailingZeros64(m1)
					m1 &= m1 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								dst = append(dst, aaSpan{y: y, x0: int32(minX + x), x1: int32(minX + spanEnd), cov: a})
								continue
							}
							dst = append(dst, aaSpan{y: y, x0: int32(minX + x), x1: int32(minX + x + 1), cov: a})
						}
						if spanA > 0 {
							dst = append(dst, aaSpan{y: y, x0: int32(minX + spanStart), x1: int32(minX + spanEnd), cov: spanA})
						}
					} else if a > 0 {
						dst = append(dst, aaSpan{y: y, x0: int32(minX + x), x1: int32(minX + x + 1), cov: a})
					}
				}
			}
			return dst
		}
		for row := r.minY; row < r.maxY; row++ {
			lo := int(r.rowMinX[row])
			hi := int(r.rowMaxX[row])
			if lo > hi {
				continue
			}
			limit := hi + 1
			base := row * w
			cellRow := r.denseCells[base : base+limit]
			y := int32(minY + row)
			cover := int32(0)
			x := lo
			for x < limit {
				c := cellRow[x]
				if c == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					x0 := x
					x++
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if spanA > 0 {
						dst = append(dst, aaSpan{y: y, x0: int32(minX + x0), x1: int32(minX + x), cov: spanA})
					}
					continue
				}
				area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
				a := calcCoverage(area, rule)
				cover += c.cover
				x0 := x
				x++
				if x < limit && cellRow[x] == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					spanStart := x
					x++
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if a > 0 {
						if a == spanA {
							dst = append(dst, aaSpan{y: y, x0: int32(minX + x0), x1: int32(minX + x), cov: a})
							continue
						}
						dst = append(dst, aaSpan{y: y, x0: int32(minX + x0), x1: int32(minX + x0 + 1), cov: a})
					}
					if spanA > 0 {
						dst = append(dst, aaSpan{y: y, x0: int32(minX + spanStart), x1: int32(minX + x), cov: spanA})
					}
				} else if a > 0 {
					dst = append(dst, aaSpan{y: y, x0: int32(minX + x0), x1: int32(minX + x0 + 1), cov: a})
				}
			}
			if limit < w {
				if tailA := calcCoverage(cover<<(aaShift+1), rule); tailA > 0 {
					dst = append(dst, aaSpan{y: y, x0: int32(minX + limit), x1: int32(minX + w), cov: tailA})
				}
			}
		}
		return dst
	}
	for row := r.minY; row < r.maxY; row++ {
		head := r.rowHead[row]
		if head == -1 {
			continue
		}
		rc := r.rowCells[:0]
		for idx := head; idx != -1; idx = r.cells[idx].next {
			rc = append(rc, r.cells[idx])
		}
		r.rowCells = rc
		sortAACells(rc)
		y := int32(minY + row)
		cover := int32(0)
		i := 0
		n := len(rc)
		for i < n {
			x := int(rc[i].x)
			cellCov := rc[i].cover
			cellArea := rc[i].area
			i++
			for i < n && int(rc[i].x) == x {
				cellCov += rc[i].cover
				cellArea += rc[i].area
				i++
			}
			area := (cover << (aaShift + 1)) + (cellCov << (aaShift + 1)) - cellArea
			a := calcCoverage(area, rule)
			cover += cellCov
			spanEnd := w
			if i < n {
				if nx := int(rc[i].x); nx < spanEnd {
					spanEnd = nx
				}
			}
			spanStart := x + 1
			if spanStart < spanEnd {
				spanA := calcCoverage(cover<<(aaShift+1), rule)
				if a > 0 && x >= 0 && x < w {
					if a == spanA {
						dst = append(dst, aaSpan{y: y, x0: int32(minX + x), x1: int32(minX + spanEnd), cov: a})
						continue
					}
					dst = append(dst, aaSpan{y: y, x0: int32(minX + x), x1: int32(minX + x + 1), cov: a})
				}
				if spanA > 0 {
					dst = append(dst, aaSpan{y: y, x0: int32(minX + spanStart), x1: int32(minX + spanEnd), cov: spanA})
				}
			} else if a > 0 && x >= 0 && x < w {
				dst = append(dst, aaSpan{y: y, x0: int32(minX + x), x1: int32(minX + x + 1), cov: a})
			}
		}
	}
	return dst
}

// sweepBatch 仅扫描活跃行活跃区间并以64项内嵌批缓冲零逃逸批量回调输出覆盖率跨度
// 入参: rule 填充规则, emit 跨度批回调
func (r *analyticRasterizer) sweepBatch(rule FillRule, emit func(spans []aaSpan)) {
	if r.minY >= r.maxY {
		return
	}
	w := r.clip.Dx()
	minX := r.clip.Min.X
	minY := r.clip.Min.Y
	batch := r.spanBatch[:]
	nb := 0
	push := func(y, x0, x1 int, cov uint8) {
		batch[nb] = aaSpan{y: int32(y), x0: int32(x0), x1: int32(x1), cov: cov}
		nb++
		if nb == len(batch) {
			emit(batch[:nb])
			nb = 0
		}
	}
	if r.dense {
		if r.denseBit {
			for row := r.minY; row < r.maxY; row++ {
				m0 := r.rowMask[row][0]
				m1 := r.rowMask[row][1]
				if m0|m1 == 0 {
					continue
				}
				base := row * w
				cellRow := r.denseCells[base : base+w]
				y := minY + row
				cover := int32(0)
				for m0 != 0 {
					x := bits.TrailingZeros64(m0)
					m0 &= m0 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m0 != 0 {
						spanEnd = bits.TrailingZeros64(m0)
					} else if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								push(y, minX+x, minX+spanEnd, a)
								continue
							}
							push(y, minX+x, minX+x+1, a)
						}
						if spanA > 0 {
							push(y, minX+spanStart, minX+spanEnd, spanA)
						}
					} else if a > 0 {
						push(y, minX+x, minX+x+1, a)
					}
				}
				for m1 != 0 {
					x := 64 + bits.TrailingZeros64(m1)
					m1 &= m1 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								push(y, minX+x, minX+spanEnd, a)
								continue
							}
							push(y, minX+x, minX+x+1, a)
						}
						if spanA > 0 {
							push(y, minX+spanStart, minX+spanEnd, spanA)
						}
					} else if a > 0 {
						push(y, minX+x, minX+x+1, a)
					}
				}
			}
			if nb > 0 {
				emit(batch[:nb])
			}
			return
		}
		for row := r.minY; row < r.maxY; row++ {
			lo := int(r.rowMinX[row])
			hi := int(r.rowMaxX[row])
			if lo > hi {
				continue
			}
			limit := hi + 1
			base := row * w
			cellRow := r.denseCells[base : base+limit]
			y := minY + row
			cover := int32(0)
			x := lo
			for x < limit {
				c := cellRow[x]
				if c == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					x0 := x
					x++
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if spanA > 0 {
						push(y, minX+x0, minX+x, spanA)
					}
					continue
				}
				area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
				a := calcCoverage(area, rule)
				cover += c.cover
				x0 := x
				x++
				if x < limit && cellRow[x] == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					spanStart := x
					x++
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if a > 0 {
						if a == spanA {
							push(y, minX+x0, minX+x, a)
							continue
						}
						push(y, minX+x0, minX+x0+1, a)
					}
					if spanA > 0 {
						push(y, minX+spanStart, minX+x, spanA)
					}
				} else if a > 0 {
					push(y, minX+x0, minX+x0+1, a)
				}
			}
			if limit < w {
				if tailA := calcCoverage(cover<<(aaShift+1), rule); tailA > 0 {
					push(y, minX+limit, minX+w, tailA)
				}
			}
		}
		if nb > 0 {
			emit(batch[:nb])
		}
		return
	}
	for row := r.minY; row < r.maxY; row++ {
		head := r.rowHead[row]
		if head == -1 {
			continue
		}
		rc := r.rowCells[:0]
		for idx := head; idx != -1; idx = r.cells[idx].next {
			rc = append(rc, r.cells[idx])
		}
		r.rowCells = rc
		sortAACells(rc)
		y := minY + row
		cover := int32(0)
		i := 0
		n := len(rc)
		for i < n {
			x := int(rc[i].x)
			cellCov := rc[i].cover
			cellArea := rc[i].area
			i++
			for i < n && int(rc[i].x) == x {
				cellCov += rc[i].cover
				cellArea += rc[i].area
				i++
			}
			area := (cover << (aaShift + 1)) + (cellCov << (aaShift + 1)) - cellArea
			a := calcCoverage(area, rule)
			cover += cellCov
			spanEnd := w
			if i < n {
				if nx := int(rc[i].x); nx < spanEnd {
					spanEnd = nx
				}
			}
			spanStart := x + 1
			if spanStart < spanEnd {
				spanA := calcCoverage(cover<<(aaShift+1), rule)
				if a > 0 && x >= 0 && x < w {
					if a == spanA {
						push(y, minX+x, minX+spanEnd, a)
						continue
					}
					push(y, minX+x, minX+x+1, a)
				}
				if spanA > 0 {
					push(y, minX+spanStart, minX+spanEnd, spanA)
				}
			} else if a > 0 && x >= 0 && x < w {
				push(y, minX+x, minX+x+1, a)
			}
		}
	}
	if nb > 0 {
		emit(batch[:nb])
	}
}

// sweepToAlphaMask 零闭包直写解析光栅器覆盖率至Alpha8掩码缓冲并返回实际非零相对包围盒
// 入参: rule 填充规则, dst 目标Alpha8缓冲, stride 目标行步长, origin 缓冲左上角像素原点, prevMask 可选前序裁剪掩码
// 返回: minX 最小相对X, minY 最小相对Y, maxX 最大相对X, maxY 最大相对Y
func (r *analyticRasterizer) sweepToAlphaMask(rule FillRule, dst []byte, stride int, origin image.Point, prevMask []byte) (minX, minY, maxX, maxY int) {
	minX, minY = math.MaxInt, math.MaxInt
	maxX, maxY = -1, -1
	if r.minY >= r.maxY {
		return minX, minY, maxX, maxY
	}
	w := r.clip.Dx()
	offX := r.clip.Min.X - origin.X
	offY := r.clip.Min.Y - origin.Y
	if r.dense {
		if r.denseBit {
			for row := r.minY; row < r.maxY; row++ {
				m0 := r.rowMask[row][0]
				m1 := r.rowMask[row][1]
				if m0|m1 == 0 {
					continue
				}
				base := row * w
				cellRow := r.denseCells[base : base+w]
				ly := offY + row
				rowOff := ly * stride
				dstRow := dst[rowOff : rowOff+stride]
				var prevRow []byte
				if prevMask != nil {
					prevRow = prevMask[rowOff : rowOff+stride]
				}
				rowMinX, rowMaxX := math.MaxInt, -1
				cover := int32(0)
				for m0 != 0 {
					x := bits.TrailingZeros64(m0)
					m0 &= m0 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m0 != 0 {
						spanEnd = bits.TrailingZeros64(m0)
					} else if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								lx0, lx1 := offX+x, offX+spanEnd
								writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, a)
								if lx0 < rowMinX {
									rowMinX = lx0
								}
								if lx1-1 > rowMaxX {
									rowMaxX = lx1 - 1
								}
								continue
							}
							lx0 := offX + x
							writeAlphaMaskSpan(dstRow, prevRow, lx0, lx0+1, a)
							if lx0 < rowMinX {
								rowMinX = lx0
							}
							if lx0 > rowMaxX {
								rowMaxX = lx0
							}
						}
						if spanA > 0 {
							lx0, lx1 := offX+spanStart, offX+spanEnd
							writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, spanA)
							if lx0 < rowMinX {
								rowMinX = lx0
							}
							if lx1-1 > rowMaxX {
								rowMaxX = lx1 - 1
							}
						}
					} else if a > 0 {
						lx0 := offX + x
						writeAlphaMaskSpan(dstRow, prevRow, lx0, lx0+1, a)
						if lx0 < rowMinX {
							rowMinX = lx0
						}
						if lx0 > rowMaxX {
							rowMaxX = lx0
						}
					}
				}
				for m1 != 0 {
					x := 64 + bits.TrailingZeros64(m1)
					m1 &= m1 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								lx0, lx1 := offX+x, offX+spanEnd
								writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, a)
								if lx0 < rowMinX {
									rowMinX = lx0
								}
								if lx1-1 > rowMaxX {
									rowMaxX = lx1 - 1
								}
								continue
							}
							lx0 := offX + x
							writeAlphaMaskSpan(dstRow, prevRow, lx0, lx0+1, a)
							if lx0 < rowMinX {
								rowMinX = lx0
							}
							if lx0 > rowMaxX {
								rowMaxX = lx0
							}
						}
						if spanA > 0 {
							lx0, lx1 := offX+spanStart, offX+spanEnd
							writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, spanA)
							if lx0 < rowMinX {
								rowMinX = lx0
							}
							if lx1-1 > rowMaxX {
								rowMaxX = lx1 - 1
							}
						}
					} else if a > 0 {
						lx0 := offX + x
						writeAlphaMaskSpan(dstRow, prevRow, lx0, lx0+1, a)
						if lx0 < rowMinX {
							rowMinX = lx0
						}
						if lx0 > rowMaxX {
							rowMaxX = lx0
						}
					}
				}
				if rowMinX <= rowMaxX {
					if rowMinX < minX {
						minX = rowMinX
					}
					if rowMaxX > maxX {
						maxX = rowMaxX
					}
					if ly < minY {
						minY = ly
					}
					if ly > maxY {
						maxY = ly
					}
				}
			}
			return minX, minY, maxX, maxY
		}
		for row := r.minY; row < r.maxY; row++ {
			lo := int(r.rowMinX[row])
			hi := int(r.rowMaxX[row])
			if lo > hi {
				continue
			}
			limit := hi + 1
			base := row * w
			cellRow := r.denseCells[base : base+limit]
			ly := offY + row
			rowOff := ly * stride
			dstRow := dst[rowOff : rowOff+stride]
			var prevRow []byte
			if prevMask != nil {
				prevRow = prevMask[rowOff : rowOff+stride]
			}
			rowMinX, rowMaxX := math.MaxInt, -1
			cover := int32(0)
			x := lo
			for x < limit {
				c := cellRow[x]
				if c == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					x0 := x
					x++
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if spanA > 0 {
						lx0, lx1 := offX+x0, offX+x
						writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, spanA)
						if lx0 < rowMinX {
							rowMinX = lx0
						}
						if lx1-1 > rowMaxX {
							rowMaxX = lx1 - 1
						}
					}
					continue
				}
				area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
				a := calcCoverage(area, rule)
				cover += c.cover
				x0 := x
				x++
				if x < limit && cellRow[x] == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					spanStart := x
					x++
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if a > 0 {
						if a == spanA {
							lx0, lx1 := offX+x0, offX+x
							writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, a)
							if lx0 < rowMinX {
								rowMinX = lx0
							}
							if lx1-1 > rowMaxX {
								rowMaxX = lx1 - 1
							}
							continue
						}
						lx0 := offX + x0
						writeAlphaMaskSpan(dstRow, prevRow, lx0, lx0+1, a)
						if lx0 < rowMinX {
							rowMinX = lx0
						}
						if lx0 > rowMaxX {
							rowMaxX = lx0
						}
					}
					if spanA > 0 {
						lx0, lx1 := offX+spanStart, offX+x
						writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, spanA)
						if lx0 < rowMinX {
							rowMinX = lx0
						}
						if lx1-1 > rowMaxX {
							rowMaxX = lx1 - 1
						}
					}
				} else if a > 0 {
					lx0 := offX + x0
					writeAlphaMaskSpan(dstRow, prevRow, lx0, lx0+1, a)
					if lx0 < rowMinX {
						rowMinX = lx0
					}
					if lx0 > rowMaxX {
						rowMaxX = lx0
					}
				}
			}
			if limit < w {
				if tailA := calcCoverage(cover<<(aaShift+1), rule); tailA > 0 {
					lx0, lx1 := offX+limit, offX+w
					writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, tailA)
					if lx0 < rowMinX {
						rowMinX = lx0
					}
					if lx1-1 > rowMaxX {
						rowMaxX = lx1 - 1
					}
				}
			}
			if rowMinX <= rowMaxX {
				if rowMinX < minX {
					minX = rowMinX
				}
				if rowMaxX > maxX {
					maxX = rowMaxX
				}
				if ly < minY {
					minY = ly
				}
				if ly > maxY {
					maxY = ly
				}
			}
		}
		return minX, minY, maxX, maxY
	}
	for row := r.minY; row < r.maxY; row++ {
		head := r.rowHead[row]
		if head == -1 {
			continue
		}
		rc := r.rowCells[:0]
		for idx := head; idx != -1; idx = r.cells[idx].next {
			rc = append(rc, r.cells[idx])
		}
		r.rowCells = rc
		sortAACells(rc)
		ly := offY + row
		rowOff := ly * stride
		dstRow := dst[rowOff : rowOff+stride]
		var prevRow []byte
		if prevMask != nil {
			prevRow = prevMask[rowOff : rowOff+stride]
		}
		rowMinX, rowMaxX := math.MaxInt, -1
		cover := int32(0)
		i := 0
		n := len(rc)
		for i < n {
			x := int(rc[i].x)
			cellCov := rc[i].cover
			cellArea := rc[i].area
			i++
			for i < n && int(rc[i].x) == x {
				cellCov += rc[i].cover
				cellArea += rc[i].area
				i++
			}
			area := (cover << (aaShift + 1)) + (cellCov << (aaShift + 1)) - cellArea
			a := calcCoverage(area, rule)
			cover += cellCov
			spanEnd := w
			if i < n {
				if nx := int(rc[i].x); nx < spanEnd {
					spanEnd = nx
				}
			}
			spanStart := x + 1
			if spanStart < spanEnd {
				spanA := calcCoverage(cover<<(aaShift+1), rule)
				if a > 0 && x >= 0 && x < w {
					if a == spanA {
						lx0, lx1 := offX+x, offX+spanEnd
						writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, a)
						if lx0 < rowMinX {
							rowMinX = lx0
						}
						if lx1-1 > rowMaxX {
							rowMaxX = lx1 - 1
						}
						continue
					}
					lx0 := offX + x
					writeAlphaMaskSpan(dstRow, prevRow, lx0, lx0+1, a)
					if lx0 < rowMinX {
						rowMinX = lx0
					}
					if lx0 > rowMaxX {
						rowMaxX = lx0
					}
				}
				if spanA > 0 {
					lx0, lx1 := offX+spanStart, offX+spanEnd
					writeAlphaMaskSpan(dstRow, prevRow, lx0, lx1, spanA)
					if lx0 < rowMinX {
						rowMinX = lx0
					}
					if lx1-1 > rowMaxX {
						rowMaxX = lx1 - 1
					}
				}
			} else if a > 0 && x >= 0 && x < w {
				lx0 := offX + x
				writeAlphaMaskSpan(dstRow, prevRow, lx0, lx0+1, a)
				if lx0 < rowMinX {
					rowMinX = lx0
				}
				if lx0 > rowMaxX {
					rowMaxX = lx0
				}
			}
		}
		if rowMinX <= rowMaxX {
			if rowMinX < minX {
				minX = rowMinX
			}
			if rowMaxX > maxX {
				maxX = rowMaxX
			}
			if ly < minY {
				minY = ly
			}
			if ly > maxY {
				maxY = ly
			}
		}
	}
	return minX, minY, maxX, maxY
}

// sweepAlphaWithBounds 单遍扫描解析光栅器同步写出字形Alpha8覆盖率到scratch并计算精确紧密包围盒与每行有效跨度
// 入参: rule 填充规则, scratch 大小至少为clip.Dx()*clip.Dy()的临时缓冲, rowFirst/rowLast 每行非零起止列输出
// 返回: minX 最小相对X, minY 最小相对Y, maxX 最大相对X, maxY 最大相对Y
func (r *analyticRasterizer) sweepAlphaWithBounds(rule FillRule, scratch []byte, rowFirst, rowLast *[glyphCacheMaxDim]int16) (minX, minY, maxX, maxY int) {
	minX, minY = math.MaxInt, math.MaxInt
	maxX, maxY = -1, -1
	if r.minY >= r.maxY {
		return minX, minY, maxX, maxY
	}
	w := r.clip.Dx()
	emitSeg := func(dstRow []byte, row, x0, x1 int, v uint8, prevX *int) {
		if *prevX < 0 {
			rowFirst[row] = int16(x0)
		} else if *prevX < x0 {
			clear(dstRow[*prevX:x0])
		}
		if x1-x0 == 1 {
			dstRow[x0] = v
		} else {
			simdWriteAlphaMaskFill(dstRow[x0:x1], v)
		}
		*prevX = x1
	}
	finishRow := func(row, prevX int) {
		if prevX < 0 {
			return
		}
		rowLast[row] = int16(prevX)
		rf := int(rowFirst[row])
		if rf < minX {
			minX = rf
		}
		if prevX-1 > maxX {
			maxX = prevX - 1
		}
		if row < minY {
			minY = row
		}
		if row > maxY {
			maxY = row
		}
	}
	if r.dense {
		if r.denseBit {
			for row := r.minY; row < r.maxY; row++ {
				rowFirst[row] = -1
				m0 := r.rowMask[row][0]
				m1 := r.rowMask[row][1]
				if m0|m1 == 0 {
					continue
				}
				base := row * w
				cellRow := r.denseCells[base : base+w]
				dstRow := scratch[base : base+w]
				prevX := -1
				cover := int32(0)
				for m0 != 0 {
					x := bits.TrailingZeros64(m0)
					m0 &= m0 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m0 != 0 {
						spanEnd = bits.TrailingZeros64(m0)
					} else if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								emitSeg(dstRow, row, x, spanEnd, a, &prevX)
								continue
							}
							emitSeg(dstRow, row, x, x+1, a, &prevX)
						}
						if spanA > 0 {
							emitSeg(dstRow, row, spanStart, spanEnd, spanA, &prevX)
						}
					} else if a > 0 {
						emitSeg(dstRow, row, x, x+1, a, &prevX)
					}
				}
				for m1 != 0 {
					x := 64 + bits.TrailingZeros64(m1)
					m1 &= m1 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								emitSeg(dstRow, row, x, spanEnd, a, &prevX)
								continue
							}
							emitSeg(dstRow, row, x, x+1, a, &prevX)
						}
						if spanA > 0 {
							emitSeg(dstRow, row, spanStart, spanEnd, spanA, &prevX)
						}
					} else if a > 0 {
						emitSeg(dstRow, row, x, x+1, a, &prevX)
					}
				}
				finishRow(row, prevX)
			}
			return minX, minY, maxX, maxY
		}
		for row := r.minY; row < r.maxY; row++ {
			rowFirst[row] = -1
			lo := int(r.rowMinX[row])
			hi := int(r.rowMaxX[row])
			if lo > hi {
				continue
			}
			limit := hi + 1
			base := row * w
			cellRow := r.denseCells[base : base+limit]
			dstRow := scratch[base : base+w]
			prevX := -1
			cover := int32(0)
			x := lo
			for x < limit {
				c := cellRow[x]
				if c == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					x0 := x
					x++
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if spanA > 0 {
						emitSeg(dstRow, row, x0, x, spanA, &prevX)
					}
					continue
				}
				area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
				a := calcCoverage(area, rule)
				cover += c.cover
				x0 := x
				x++
				if x < limit && cellRow[x] == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					spanStart := x
					x++
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if a > 0 {
						if a == spanA {
							emitSeg(dstRow, row, x0, x, a, &prevX)
							continue
						}
						emitSeg(dstRow, row, x0, x0+1, a, &prevX)
					}
					if spanA > 0 {
						emitSeg(dstRow, row, spanStart, x, spanA, &prevX)
					}
				} else if a > 0 {
					emitSeg(dstRow, row, x0, x0+1, a, &prevX)
				}
			}
			if limit < w {
				if tailA := calcCoverage(cover<<(aaShift+1), rule); tailA > 0 {
					emitSeg(dstRow, row, limit, w, tailA, &prevX)
				}
			}
			finishRow(row, prevX)
		}
		return minX, minY, maxX, maxY
	}
	for row := r.minY; row < r.maxY; row++ {
		rowFirst[row] = -1
		head := r.rowHead[row]
		if head == -1 {
			continue
		}
		rc := r.rowCells[:0]
		for idx := head; idx != -1; idx = r.cells[idx].next {
			rc = append(rc, r.cells[idx])
		}
		r.rowCells = rc
		sortAACells(rc)
		base := row * w
		dstRow := scratch[base : base+w]
		prevX := -1
		cover := int32(0)
		i := 0
		n := len(rc)
		for i < n {
			x := int(rc[i].x)
			cellCov := rc[i].cover
			cellArea := rc[i].area
			i++
			for i < n && int(rc[i].x) == x {
				cellCov += rc[i].cover
				cellArea += rc[i].area
				i++
			}
			area := (cover << (aaShift + 1)) + (cellCov << (aaShift + 1)) - cellArea
			a := calcCoverage(area, rule)
			cover += cellCov
			spanEnd := w
			if i < n {
				if nx := int(rc[i].x); nx < spanEnd {
					spanEnd = nx
				}
			}
			spanStart := x + 1
			if spanStart < spanEnd {
				spanA := calcCoverage(cover<<(aaShift+1), rule)
				if a > 0 && x >= 0 && x < w {
					if a == spanA {
						emitSeg(dstRow, row, x, spanEnd, a, &prevX)
						continue
					}
					emitSeg(dstRow, row, x, x+1, a, &prevX)
				}
				if spanA > 0 {
					emitSeg(dstRow, row, spanStart, spanEnd, spanA, &prevX)
				}
			} else if a > 0 && x >= 0 && x < w {
				emitSeg(dstRow, row, x, x+1, a, &prevX)
			}
		}
		finishRow(row, prevX)
	}
	return minX, minY, maxX, maxY
}

// sweepSolidRGBA8 零闭包仅扫活跃跨度将解析光栅器覆盖率直接合成纯色到RGBA8 sRGB表面（无裁剪常规混合外提快路径）
// 入参: rule 填充规则, target 目标RGBA8表面, origin 目标原点, tileRect 瓦片矩形, clipMask 可选裁剪掩码, px 预乘纯色, blend 混合模式
func (r *analyticRasterizer) sweepSolidRGBA8(rule FillRule, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte, px color.RGBA, blend BlendMode) {
	if r.minY >= r.maxY {
		return
	}
	w := r.clip.Dx()
	minX := r.clip.Min.X
	minY := r.clip.Min.Y
	if clipMask == nil && blend == BlendNormal {
		if px.A == 0 {
			return
		}
		px32 := uint32(px.R) | uint32(px.G)<<8 | uint32(px.B)<<16 | uint32(px.A)<<24
		opaque := px.A == 255
		xBaseOff := (minX - origin.X) * 4
		if r.dense {
			if r.denseBit {
				for row := r.minY; row < r.maxY; row++ {
					m0 := r.rowMask[row][0]
					m1 := r.rowMask[row][1]
					if m0|m1 == 0 {
						continue
					}
					base := row * w
					cellRow := r.denseCells[base : base+w]
					y := minY + row
					rowBase := target.Data[(y-origin.Y)*target.Stride+xBaseOff:]
					cover := int32(0)
					for m0 != 0 {
						x := bits.TrailingZeros64(m0)
						m0 &= m0 - 1
						c := cellRow[x]
						area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
						a := calcCoverage(area, rule)
						cover += c.cover
						spanEnd := w
						if m0 != 0 {
							spanEnd = bits.TrailingZeros64(m0)
						} else if m1 != 0 {
							spanEnd = 64 + bits.TrailingZeros64(m1)
						}
						spanStart := x + 1
						if spanStart < spanEnd {
							spanA := calcCoverage(cover<<(aaShift+1), rule)
							if a > 0 {
								if a == spanA {
									blendSolidNormalSpanRGBA8(rowBase, x, spanEnd, px, px32, opaque, a)
									continue
								}
								blendSolidNormalSpanRGBA8(rowBase, x, x+1, px, px32, opaque, a)
							}
							if spanA > 0 {
								blendSolidNormalSpanRGBA8(rowBase, spanStart, spanEnd, px, px32, opaque, spanA)
							}
						} else if a > 0 {
							blendSolidNormalSpanRGBA8(rowBase, x, x+1, px, px32, opaque, a)
						}
					}
					for m1 != 0 {
						x := 64 + bits.TrailingZeros64(m1)
						m1 &= m1 - 1
						c := cellRow[x]
						area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
						a := calcCoverage(area, rule)
						cover += c.cover
						spanEnd := w
						if m1 != 0 {
							spanEnd = 64 + bits.TrailingZeros64(m1)
						}
						spanStart := x + 1
						if spanStart < spanEnd {
							spanA := calcCoverage(cover<<(aaShift+1), rule)
							if a > 0 {
								if a == spanA {
									blendSolidNormalSpanRGBA8(rowBase, x, spanEnd, px, px32, opaque, a)
									continue
								}
								blendSolidNormalSpanRGBA8(rowBase, x, x+1, px, px32, opaque, a)
							}
							if spanA > 0 {
								blendSolidNormalSpanRGBA8(rowBase, spanStart, spanEnd, px, px32, opaque, spanA)
							}
						} else if a > 0 {
							blendSolidNormalSpanRGBA8(rowBase, x, x+1, px, px32, opaque, a)
						}
					}
				}
				return
			}
			for row := r.minY; row < r.maxY; row++ {
				lo := int(r.rowMinX[row])
				hi := int(r.rowMaxX[row])
				if lo > hi {
					continue
				}
				limit := hi + 1
				base := row * w
				cellRow := r.denseCells[base : base+limit]
				y := minY + row
				rowBase := target.Data[(y-origin.Y)*target.Stride+xBaseOff:]
				cover := int32(0)
				x := lo
				for x < limit {
					c := cellRow[x]
					if c == (denseCell{}) {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						x0 := x
						x++
						for x+4 <= limit && cellRow[x] == (denseCell{}) && cellRow[x+1] == (denseCell{}) && cellRow[x+2] == (denseCell{}) && cellRow[x+3] == (denseCell{}) {
							x += 4
						}
						for x < limit && cellRow[x] == (denseCell{}) {
							x++
						}
						if spanA > 0 {
							blendSolidNormalSpanRGBA8(rowBase, x0, x, px, px32, opaque, spanA)
						}
						continue
					}
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					x0 := x
					x++
					if x < limit && cellRow[x] == (denseCell{}) {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						spanStart := x
						x++
						for x+4 <= limit && cellRow[x] == (denseCell{}) && cellRow[x+1] == (denseCell{}) && cellRow[x+2] == (denseCell{}) && cellRow[x+3] == (denseCell{}) {
							x += 4
						}
						for x < limit && cellRow[x] == (denseCell{}) {
							x++
						}
						if a > 0 {
							if a == spanA {
								blendSolidNormalSpanRGBA8(rowBase, x0, x, px, px32, opaque, a)
								continue
							}
							blendSolidNormalSpanRGBA8(rowBase, x0, x0+1, px, px32, opaque, a)
						}
						if spanA > 0 {
							blendSolidNormalSpanRGBA8(rowBase, spanStart, x, px, px32, opaque, spanA)
						}
					} else if a > 0 {
						blendSolidNormalSpanRGBA8(rowBase, x0, x0+1, px, px32, opaque, a)
					}
				}
				if limit < w {
					if tailA := calcCoverage(cover<<(aaShift+1), rule); tailA > 0 {
						blendSolidNormalSpanRGBA8(rowBase, limit, w, px, px32, opaque, tailA)
					}
				}
			}
			return
		}
		for row := r.minY; row < r.maxY; row++ {
			head := r.rowHead[row]
			if head == -1 {
				continue
			}
			rc := r.rowCells[:0]
			for idx := head; idx != -1; idx = r.cells[idx].next {
				rc = append(rc, r.cells[idx])
			}
			r.rowCells = rc
			sortAACells(rc)
			y := minY + row
			rowBase := target.Data[(y-origin.Y)*target.Stride+xBaseOff:]
			cover := int32(0)
			i := 0
			n := len(rc)
			for i < n {
				x := int(rc[i].x)
				cellCov := rc[i].cover
				cellArea := rc[i].area
				i++
				for i < n && int(rc[i].x) == x {
					cellCov += rc[i].cover
					cellArea += rc[i].area
					i++
				}
				area := (cover << (aaShift + 1)) + (cellCov << (aaShift + 1)) - cellArea
				a := calcCoverage(area, rule)
				cover += cellCov
				spanEnd := w
				if i < n {
					if nx := int(rc[i].x); nx < spanEnd {
						spanEnd = nx
					}
				}
				spanStart := x + 1
				if spanStart < spanEnd {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					if a > 0 && x >= 0 && x < w {
						if a == spanA {
							blendSolidNormalSpanRGBA8(rowBase, x, spanEnd, px, px32, opaque, a)
							continue
						}
						blendSolidNormalSpanRGBA8(rowBase, x, x+1, px, px32, opaque, a)
					}
					if spanA > 0 {
						blendSolidNormalSpanRGBA8(rowBase, spanStart, spanEnd, px, px32, opaque, spanA)
					}
				} else if a > 0 && x >= 0 && x < w {
					blendSolidNormalSpanRGBA8(rowBase, x, x+1, px, px32, opaque, a)
				}
			}
		}
		return
	}
	tw := tileRect.Dx()
	if r.dense {
		if r.denseBit {
			for row := r.minY; row < r.maxY; row++ {
				m0 := r.rowMask[row][0]
				m1 := r.rowMask[row][1]
				if m0|m1 == 0 {
					continue
				}
				base := row * w
				cellRow := r.denseCells[base : base+w]
				y := minY + row
				rowData := target.Data[(y-origin.Y)*target.Stride:]
				cover := int32(0)
				for m0 != 0 {
					x := bits.TrailingZeros64(m0)
					m0 &= m0 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m0 != 0 {
						spanEnd = bits.TrailingZeros64(m0)
					} else if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x, minX+spanEnd, a)
								continue
							}
							blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x, minX+x+1, a)
						}
						if spanA > 0 {
							blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+spanStart, minX+spanEnd, spanA)
						}
					} else if a > 0 {
						blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x, minX+x+1, a)
					}
				}
				for m1 != 0 {
					x := 64 + bits.TrailingZeros64(m1)
					m1 &= m1 - 1
					c := cellRow[x]
					area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
					a := calcCoverage(area, rule)
					cover += c.cover
					spanEnd := w
					if m1 != 0 {
						spanEnd = 64 + bits.TrailingZeros64(m1)
					}
					spanStart := x + 1
					if spanStart < spanEnd {
						spanA := calcCoverage(cover<<(aaShift+1), rule)
						if a > 0 {
							if a == spanA {
								blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x, minX+spanEnd, a)
								continue
							}
							blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x, minX+x+1, a)
						}
						if spanA > 0 {
							blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+spanStart, minX+spanEnd, spanA)
						}
					} else if a > 0 {
						blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x, minX+x+1, a)
					}
				}
			}
			return
		}
		for row := r.minY; row < r.maxY; row++ {
			lo := int(r.rowMinX[row])
			hi := int(r.rowMaxX[row])
			if lo > hi {
				continue
			}
			limit := hi + 1
			base := row * w
			cellRow := r.denseCells[base : base+limit]
			y := minY + row
			rowData := target.Data[(y-origin.Y)*target.Stride:]
			cover := int32(0)
			x := lo
			for x < limit {
				c := cellRow[x]
				if c == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					x0 := x
					x++
					for x+4 <= limit && cellRow[x] == (denseCell{}) && cellRow[x+1] == (denseCell{}) && cellRow[x+2] == (denseCell{}) && cellRow[x+3] == (denseCell{}) {
						x += 4
					}
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if spanA > 0 {
						blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x0, minX+x, spanA)
					}
					continue
				}
				area := (cover << (aaShift + 1)) + (c.cover << (aaShift + 1)) - c.area
				a := calcCoverage(area, rule)
				cover += c.cover
				x0 := x
				x++
				if x < limit && cellRow[x] == (denseCell{}) {
					spanA := calcCoverage(cover<<(aaShift+1), rule)
					spanStart := x
					x++
					for x+4 <= limit && cellRow[x] == (denseCell{}) && cellRow[x+1] == (denseCell{}) && cellRow[x+2] == (denseCell{}) && cellRow[x+3] == (denseCell{}) {
						x += 4
					}
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if a > 0 {
						if a == spanA {
							blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x0, minX+x, a)
							continue
						}
						blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x0, minX+x0+1, a)
					}
					if spanA > 0 {
						blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+spanStart, minX+x, spanA)
					}
				} else if a > 0 {
					blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x0, minX+x0+1, a)
				}
			}
			if limit < w {
				if tailA := calcCoverage(cover<<(aaShift+1), rule); tailA > 0 {
					blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+limit, minX+w, tailA)
				}
			}
		}
		return
	}
	for row := r.minY; row < r.maxY; row++ {
		head := r.rowHead[row]
		if head == -1 {
			continue
		}
		rc := r.rowCells[:0]
		for idx := head; idx != -1; idx = r.cells[idx].next {
			rc = append(rc, r.cells[idx])
		}
		r.rowCells = rc
		sortAACells(rc)
		y := minY + row
		rowData := target.Data[(y-origin.Y)*target.Stride:]
		cover := int32(0)
		i := 0
		n := len(rc)
		for i < n {
			x := int(rc[i].x)
			cellCov := rc[i].cover
			cellArea := rc[i].area
			i++
			for i < n && int(rc[i].x) == x {
				cellCov += rc[i].cover
				cellArea += rc[i].area
				i++
			}
			area := (cover << (aaShift + 1)) + (cellCov << (aaShift + 1)) - cellArea
			a := calcCoverage(area, rule)
			cover += cellCov
			spanEnd := w
			if i < n {
				if nx := int(rc[i].x); nx < spanEnd {
					spanEnd = nx
				}
			}
			spanStart := x + 1
			if spanStart < spanEnd {
				spanA := calcCoverage(cover<<(aaShift+1), rule)
				if a > 0 && x >= 0 && x < w {
					if a == spanA {
						blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x, minX+spanEnd, a)
						continue
					}
					blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x, minX+x+1, a)
				}
				if spanA > 0 {
					blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+spanStart, minX+spanEnd, spanA)
				}
			} else if a > 0 && x >= 0 && x < w {
				blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, minX+x, minX+x+1, a)
			}
		}
	}
}
