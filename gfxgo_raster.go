// Copyright 2026 肖其顿 (XIAO QI DUN)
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
	"image"
	"math"
	"sync"
)

// 解析面积抗锯齿亚像素定点常量（256级精度）
const (
	aaShift = 8
	aaScale = 1 << aaShift
	aaMask  = aaScale - 1
)

// aaCell 保存单个像素在当前扫描行内的累计穿行高度与二倍面积
type aaCell struct {
	x     int32
	cover int32
	area  int32
	next  int32
}

// analyticRasterizer 实现基于256级解析面积覆盖的单遍零分配光栅化器
type analyticRasterizer struct {
	clip       image.Rectangle
	cells      []aaCell
	rowHead    []int32
	activeRows []int32
	rowCells   []aaCell
	minY       int
	maxY       int
}

// rasterizerPool 复用解析光栅器及内部切片缓冲，降低渲染堆分配
var rasterizerPool = sync.Pool{
	New: func() any {
		return &analyticRasterizer{
			cells:      make([]aaCell, 0, 4096),
			activeRows: make([]int32, 0, 256),
			rowCells:   make([]aaCell, 0, 256),
		}
	},
}

// acquireRasterizer 从复用池借出并初始化裁剪区域的解析光栅器
// 入参: clip 目标像素裁剪矩形
// 返回: *analyticRasterizer 光栅器实例
func acquireRasterizer(clip image.Rectangle) *analyticRasterizer {
	r := rasterizerPool.Get().(*analyticRasterizer)
	r.reset(clip)
	return r
}

// releaseRasterizer 将光栅器归还复用池（超大临时缓冲按上限截断避免常驻内存膨胀）
// 入参: r 光栅器实例
func releaseRasterizer(r *analyticRasterizer) {
	if r == nil {
		return
	}
	if cap(r.cells) > 1<<18 {
		r.cells = make([]aaCell, 0, 4096)
	}
	if cap(r.rowHead) > 8192 {
		r.rowHead = nil
	}
	rasterizerPool.Put(r)
}

// reset 重置光栅器至新的像素裁剪区域并清空上次活跃行索引
// 入参: clip 目标裁剪矩形
func (r *analyticRasterizer) reset(clip image.Rectangle) {
	for _, row := range r.activeRows {
		if int(row) < len(r.rowHead) {
			r.rowHead[row] = -1
		}
	}
	r.activeRows = r.activeRows[:0]
	r.cells = r.cells[:0]
	r.clip = clip
	h := clip.Dy()
	if h < 0 {
		h = 0
	}
	if len(r.rowHead) < h {
		oldLen := len(r.rowHead)
		r.rowHead = append(r.rowHead, make([]int32, h-oldLen)...)
		for i := oldLen; i < h; i++ {
			r.rowHead[i] = -1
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
	isAffine := m.IsAffine()
	if isAffine {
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
				prev := cur
				FlattenQuad(cur, p1, p2, tol, func(next Point) {
					r.addLine(prev, next)
					prev = next
				})
				cur = p2
			case VerbCubic:
				q0, q1, q2 := pts[pi], pts[pi+1], pts[pi+2]
				pi += 3
				p1 := Point{X: m0*q0.X + m1*q0.Y + m2, Y: m3*q0.X + m4*q0.Y + m5}
				p2 := Point{X: m0*q1.X + m1*q1.Y + m2, Y: m3*q1.X + m4*q1.Y + m5}
				p3 := Point{X: m0*q2.X + m1*q2.Y + m2, Y: m3*q2.X + m4*q2.Y + m5}
				prev := cur
				FlattenCubic(cur, p1, p2, p3, tol, func(next Point) {
					r.addLine(prev, next)
					prev = next
				})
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

// addLine 将单条浮点有向线段转换为256级亚像素精确面积与覆盖单元格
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
	dxdy := (x1 - x0) / (y1 - y0)
	if y0 < minYf {
		x0 += (minYf - y0) * dxdy
		y0 = minYf
	}
	if y1 > maxYf {
		x1 -= (y1 - maxYf) * dxdy
		y1 = maxYf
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
		curY := fy0
		for row := ey0; row <= ey1; row++ {
			nextY := int64(row+1) << aaShift
			if nextY > fy1 {
				nextY = fy1
			}
			r.addCell(row, 0, int32(nextY-curY)*dir, 0)
			curY = nextY
		}
		return
	}
	fx0 := fastRoundInt64((x0 - minXf) * aaScale)
	fx1 := fastRoundInt64((x1 - minXf) * aaScale)
	if ey0 == ey1 {
		r.addScanlineSeg(ey0, fx0, fx1, int32(fy1-fy0)*dir)
		return
	}
	dxPerY := float64(fx1-fx0) / float64(fy1-fy0)
	curX := fx0
	curY := fy0
	for row := ey0; row <= ey1; row++ {
		nextY := int64(row+1) << aaShift
		if nextY > fy1 {
			nextY = fy1
		}
		var nextX int64
		if nextY == fy1 {
			nextX = fx1
		} else {
			nextX = fx0 + fastRoundInt64(dxPerY*float64(nextY-fy0))
		}
		r.addScanlineSeg(row, curX, nextX, int32(nextY-curY)*dir)
		curX = nextX
		curY = nextY
	}
}

// addScanlineSeg 将单行扫描线内的一段亚像素线段精确分解到跨越的每个像素单元格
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
	if fx0 == fx1 {
		ex := int32(fx0 >> aaShift)
		if ex < 0 {
			r.addCell(row, 0, cover, 0)
			return
		}
		if ex >= w {
			return
		}
		rx := int32(fx0 & aaMask)
		r.addCell(row, ex, cover, cover*(rx*2))
		return
	}
	ex0 := int32(fx0 >> aaShift)
	ex1 := int32(fx1 >> aaShift)
	if ex0 == ex1 {
		if ex0 < 0 {
			r.addCell(row, 0, cover, 0)
			return
		}
		if ex0 >= w {
			return
		}
		rx0 := int32(fx0 & aaMask)
		rx1 := int32(fx1 & aaMask)
		r.addCell(row, ex0, cover, cover*(rx0+rx1))
		return
	}
	covPerX := float64(cover) / float64(fx1-fx0)
	curX := fx0
	curCov := int32(0)
	if fx0 < fx1 {
		if fx0 < 0 {
			leftCov := int32(fastRoundInt64(covPerX * float64(-fx0)))
			if leftCov != 0 {
				r.addCell(row, 0, leftCov, 0)
			}
			curX = 0
			curCov = leftCov
			ex0 = 0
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
				targetCov := int32(fastRoundInt64(covPerX * float64(nextX-fx0)))
				segCov = targetCov - curCov
				curCov = targetCov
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
	if fx0 >= maxFX {
		curX = maxFX
		curCov = int32(fastRoundInt64(covPerX * float64(maxFX-fx0)))
		ex0 = w - 1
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
			targetCov := int32(fastRoundInt64(covPerX * float64(nextX-fx0)))
			segCov = targetCov - curCov
			curCov = targetCov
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

// addCell 向指定扫描行的单元格链表追加单条面积覆盖记录，相邻同坐标单元格原地合并
// 入参: row 相对行号, x 相对像素X, cover 高度覆盖, area 二倍梯形面积
func (r *analyticRasterizer) addCell(row int, x, cover, area int32) {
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

// sweep 扫描全部活跃行并按填充规则合并同坐标单元格，以连续Run-Length Span形式回调输出覆盖率
// 入参: rule 填充规则, emit 跨度回调(设备行Y, 起始设备X, 结束设备X(不含), 覆盖率[1..255])
func (r *analyticRasterizer) sweep(rule FillRule, emit func(y, x0, x1 int, cov uint8)) {
	if r.minY >= r.maxY {
		return
	}
	w := r.clip.Dx()
	minX := r.clip.Min.X
	minY := r.clip.Min.Y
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
						emit(y, minX+x, minX+spanEnd, a)
						continue
					}
					emit(y, minX+x, minX+x+1, a)
				}
				if spanA > 0 {
					emit(y, minX+spanStart, minX+spanEnd, spanA)
				}
			} else if a > 0 && x >= 0 && x < w {
				emit(y, minX+x, minX+x+1, a)
			}
		}
	}
}

// sortAACells 对单行单元格按X坐标执行低开销插入或希尔排序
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
	for gap := n / 2; gap > 0; gap /= 2 {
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

// calcCoverage 将累计定点面积按非零或奇偶规则映射为[0..255]抗锯齿覆盖率
// 入参: area 累计面积（满像素对应2*256*256=131072）, rule 填充规则
// 返回: uint8 抗锯齿覆盖率
func calcCoverage(area int32, rule FillRule) uint8 {
	if area < 0 {
		area = -area
	}
	cov := area >> (aaShift + 1)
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
