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
	"image/color"
	"math"
	"math/bits"
	"sync"
)

// 解析面积抗锯齿亚像素定点常量与128x128稠密光栅化像素阈值
const (
	aaShift        = 8
	aaScale        = 1 << aaShift
	aaMask         = aaScale - 1
	denseMaxPixels = 16384
)

// aaCell 保存单个像素在当前扫描行内的累计穿行高度与二倍面积
type aaCell struct {
	x     int32
	cover int32
	area  int32
	next  int32
}

// aaSpan 表示单条水平覆盖率跨度，供栈上批量回调复用
type aaSpan struct {
	y   int
	x0  int
	x1  int
	cov uint8
}

// denseCell 将单个像素的累计覆盖与二倍面积紧邻布局以消除L1缓存组冲突并支持单条64位零值判定
type denseCell struct {
	cover int32
	area  int32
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
	edgeCells  int
	minY       int
	maxY       int
}

// rasterizerPool 复用解析光栅器并按需小容量起步以压低初始内存峰值
var rasterizerPool = sync.Pool{
	New: func() any {
		return new(analyticRasterizer)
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

// releaseRasterizer 将光栅器归还复用池（仅清零活跃跨度并按上限截断超大临时缓冲）
// 入参: r 光栅器实例
func releaseRasterizer(r *analyticRasterizer) {
	if r == nil {
		return
	}
	if r.dense && r.minY < r.maxY {
		r.clearDenseActive()
		r.minY = r.maxY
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

// cellCount 返回当前帧光栅化累计写入的单元格数，供预算限额记账
// 返回: int 单元格总数
func (r *analyticRasterizer) cellCount() int {
	if r.dense {
		return r.edgeCells
	}
	return len(r.cells)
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
	r.edgeCells = 0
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

// addQuad 内联分段重锚定前向差分将二次贝塞尔直接离散写入光栅器，消除闭包开销
// 入参: p0 起点, p1 控制点, p2 终点, tol 弦高容差
func (r *analyticRasterizer) addQuad(p0, p1, p2 Point, tol float64) {
	ax := p0.X - 2*p1.X + p2.X
	ay := p0.Y - 2*p1.Y + p2.Y
	dSq := ax*ax + ay*ay
	thresh := 4 * tol
	if dSq <= thresh*thresh {
		r.addLine(p0, p2)
		return
	}
	n := int(math.Ceil(math.Sqrt(0.25 * math.Sqrt(dSq) / tol)))
	if n > 2048 {
		n = 2048
	}
	if n <= 1 {
		r.addLine(p0, p2)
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

// addCubic 内联分段重锚定前向差分将三次贝塞尔直接离散写入光栅器，消除闭包开销
// 入参: p0 起点, p1 控制点1, p2 控制点2, p3 终点, tol 弦高容差
func (r *analyticRasterizer) addCubic(p0, p1, p2, p3 Point, tol float64) {
	d1x := p0.X - 2*p1.X + p2.X
	d1y := p0.Y - 2*p1.Y + p2.Y
	d2x := p1.X - 2*p2.X + p3.X
	d2y := p1.Y - 2*p2.Y + p3.Y
	dSq := max(d1x*d1x+d1y*d1y, d2x*d2x+d2y*d2y)
	thresh := tol * (4.0 / 3.0)
	if dSq <= thresh*thresh {
		r.addLine(p0, p3)
		return
	}
	n := int(math.Ceil(math.Sqrt(0.75 * math.Sqrt(dSq) / tol)))
	if n > 2048 {
		n = 2048
	}
	if n <= 1 {
		r.addLine(p0, p3)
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

// floorDivMod64 对正除数执行向下取整欧几里得除法，保证余数严格落在[0,den)
// 入参: num 被除数, den 正除数
// 返回: int64 商, int64 非负余数
func floorDivMod64(num, den int64) (int64, int64) {
	q := num / den
	rem := num % den
	if rem < 0 {
		rem += den
		q--
	}
	return q, rem
}

// addLine 将单条浮点有向线段以纯整数24.8定点DDA转换为256级亚像素精确面积与覆盖单元格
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
		ex := int32(fx0 >> aaShift)
		if ex >= w {
			return
		}
		rx2 := int32(0)
		if ex < 0 {
			ex = 0
		} else {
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
			r.edgeCells += ey1 - ey0 - 1
		} else {
			for row := ey0 + 1; row < ey1; row++ {
				r.addCell(row, ex, fullCov, fullArea)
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
	dx := fx1 - fx0
	dy := fy1 - fy0
	adx := dx
	if adx < 0 {
		adx = -adx
	}
	if adx < (1<<30) && dy < (1<<30) {
		den := dy << 1
		first := (int64(ey0+1) << aaShift) - fy0
		q0, err := floorDivMod64(first*(dx<<1)+dy, den)
		nextX := fx0 + q0
		r.addScanlineSeg(ey0, fx0, nextX, int32(first)*dir)
		curX := nextX
		if ey0+1 < ey1 {
			lift, rem := floorDivMod64(dx<<(aaShift+1), den)
			fullCov := int32(aaScale) * dir
			for row := ey0 + 1; row < ey1; row++ {
				nextX = curX + lift
				err += rem
				if err >= den {
					err -= den
					nextX++
				}
				r.addScanlineSeg(row, curX, nextX, fullCov)
				curX = nextX
			}
		}
		lastCov := int32(fy1-(int64(ey1)<<aaShift)) * dir
		r.addScanlineSeg(ey1, curX, fx1, lastCov)
		return
	}
	dxPerY := float64(dx) / float64(dy)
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

// addScanlineSeg 将单行扫描线内的一段亚像素线段以纯整数24.8定点DDA精确分解到跨越的每个像素单元格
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
	ex0 := int32(fx0 >> aaShift)
	ex1 := int32(fx1 >> aaShift)
	if ex0 == ex1 {
		rx0 := int32(fx0 & aaMask)
		rx1 := int32(fx1 & aaMask)
		r.addCell(row, ex0, cover, cover*(rx0+rx1))
		return
	}
	dx := fx1 - fx0
	adx := dx
	if adx < 0 {
		adx = -adx
	}
	if adx < (1 << 30) {
		den := adx << 1
		c2 := int64(cover) << 1
		curX := fx0
		curCov := int32(0)
		if fx0 < fx1 {
			var targetCov int64
			var err int64
			var lift, rem int64
			hasLift := false
			if fx0 < 0 {
				targetCov, err = floorDivMod64((-fx0)*c2+adx, den)
				leftCov := int32(targetCov)
				if leftCov != 0 {
					r.addCell(row, 0, leftCov, 0)
				}
				curX = 0
				curCov = leftCov
				ex0 = 0
				if ex1 == 0 {
					segCov := cover - curCov
					if segCov != 0 {
						r.addCell(row, 0, segCov, segCov*int32(fx1))
					}
					return
				}
				lift, rem = floorDivMod64(c2<<aaShift, den)
				hasLift = true
				targetCov += lift
				err += rem
				if err >= den {
					err -= den
					targetCov++
				}
			} else {
				first := (int64(ex0+1) << aaShift) - fx0
				targetCov, err = floorDivMod64(first*c2+adx, den)
			}
			endEx := ex1
			if endEx >= w {
				endEx = w - 1
			}
			if !hasLift && ex0 < endEx {
				lift, rem = floorDivMod64(c2<<aaShift, den)
			}
			for x := ex0; x <= endEx; x++ {
				var nextX int64
				var segCov int32
				if x == ex1 {
					nextX = fx1
					segCov = cover - curCov
				} else {
					nextX = int64(x+1) << aaShift
					tc := int32(targetCov)
					segCov = tc - curCov
					curCov = tc
					targetCov += lift
					err += rem
					if err >= den {
						err -= den
						targetCov++
					}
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
		var targetCov int64
		var err int64
		var lift, rem int64
		hasLift := false
		if fx0 >= maxFX {
			targetCov, err = floorDivMod64((fx0-maxFX)*c2+adx, den)
			curX = maxFX
			curCov = int32(targetCov)
			ex0 = w - 1
			if ex1 == ex0 {
				segCov := cover - curCov
				if segCov != 0 {
					base := int64(ex0) << aaShift
					r.addCell(row, ex0, segCov, segCov*(aaScale+int32(fx1-base)))
				}
				return
			}
			lift, rem = floorDivMod64(c2<<aaShift, den)
			hasLift = true
			targetCov += lift
			err += rem
			if err >= den {
				err -= den
				targetCov++
			}
		} else {
			first := fx0 - (int64(ex0) << aaShift)
			targetCov, err = floorDivMod64(first*c2+adx, den)
		}
		endEx := ex1
		if endEx < 0 {
			endEx = 0
		}
		if !hasLift && ex0 > endEx {
			lift, rem = floorDivMod64(c2<<aaShift, den)
		}
		for x := ex0; x >= endEx; x-- {
			var nextX int64
			var segCov int32
			if x == ex1 {
				nextX = fx1
				segCov = cover - curCov
			} else {
				nextX = int64(x) << aaShift
				tc := int32(targetCov)
				segCov = tc - curCov
				curCov = tc
				targetCov += lift
				err += rem
				if err >= den {
					err -= den
					targetCov++
				}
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
			if remCov := cover - curCov; remCov != 0 {
				r.addCell(row, 0, remCov, 0)
			}
		}
		return
	}
	covPerX := float64(cover) / float64(dx)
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

// addCell 向稠密数组（同步更新行活跃跨度）或扫描行单元格链表累加单条面积覆盖记录
// 入参: row 相对行号, x 相对像素X, cover 高度覆盖, area 二倍梯形面积
func (r *analyticRasterizer) addCell(row int, x, cover, area int32) {
	if r.dense {
		idx := row*r.denseW + int(x)
		r.denseCells[idx].cover += cover
		r.denseCells[idx].area += area
		if r.denseBit {
			r.rowMask[row][uint(x)>>6] |= uint64(1) << (uint(x) & 63)
		} else {
			if x < r.rowMinX[row] {
				r.rowMinX[row] = x
			}
			if x > r.rowMaxX[row] {
				r.rowMaxX[row] = x
			}
		}
		r.edgeCells++
		return
	}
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

// sweepBatch 仅扫描活跃行活跃区间并以64项栈上批缓冲批量回调输出覆盖率跨度
// 入参: rule 填充规则, emit 跨度批回调
func (r *analyticRasterizer) sweepBatch(rule FillRule, emit func(spans []aaSpan)) {
	if r.minY >= r.maxY {
		return
	}
	w := r.clip.Dx()
	minX := r.clip.Min.X
	minY := r.clip.Min.Y
	var batch [64]aaSpan
	nb := 0
	push := func(y, x0, x1 int, cov uint8) {
		batch[nb] = aaSpan{y: y, x0: x0, x1: x1, cov: cov}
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

// blendSolidClippedSpanRGBA8 将纯色预乘RGBA8跨度结合可选裁剪掩码与混合模式写入目标行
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
		x := x0
		for x < x1 {
			mc := clipMask[mRow+(x-tileRect.Min.X)]
			if mc == 0 {
				x++
				continue
			}
			if mc == 255 {
				runStart := x
				x++
				for x < x1 && clipMask[mRow+(x-tileRect.Min.X)] == 255 {
					x++
				}
				blendSolidSpanRGBA8(rowData[(runStart-origin.X)*4:], px.R, px.G, px.B, px.A, cov, x-runStart)
				continue
			}
			c := uint8(div255(uint32(cov) * uint32(mc)))
			if c != 0 {
				blendPixelRGBA8(rowData[(x-origin.X)*4:], px.R, px.G, px.B, px.A, c, BlendNormal)
			}
			x++
		}
		return
	}
	for x := x0; x < x1; x++ {
		c := cov
		if clipMask != nil {
			mc := clipMask[mRow+(x-tileRect.Min.X)]
			if mc == 0 {
				continue
			}
			c = uint8(div255(uint32(cov) * uint32(mc)))
			if c == 0 {
				continue
			}
		}
		blendPixelRGBA8(rowData[(x-origin.X)*4:], px.R, px.G, px.B, px.A, c, blend)
	}
}

// sweepSolidRGBA8 零闭包仅扫活跃跨度将解析光栅器覆盖率直接合成纯色到RGBA8 sRGB表面
// 入参: rule 填充规则, target 目标RGBA8表面, origin 目标原点, tileRect 瓦片矩形, clipMask 可选裁剪掩码, px 预乘纯色, blend 混合模式
func (r *analyticRasterizer) sweepSolidRGBA8(rule FillRule, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte, px color.RGBA, blend BlendMode) {
	if r.minY >= r.maxY {
		return
	}
	w := r.clip.Dx()
	minX := r.clip.Min.X
	minY := r.clip.Min.Y
	tw := tileRect.Dx()
	drawSpan := func(rowData []byte, y, x0, x1 int, cov uint8) {
		blendSolidClippedSpanRGBA8(rowData, px, blend, origin, tileRect, tw, clipMask, y, x0, x1, cov)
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
								drawSpan(rowData, y, minX+x, minX+spanEnd, a)
								continue
							}
							drawSpan(rowData, y, minX+x, minX+x+1, a)
						}
						if spanA > 0 {
							drawSpan(rowData, y, minX+spanStart, minX+spanEnd, spanA)
						}
					} else if a > 0 {
						drawSpan(rowData, y, minX+x, minX+x+1, a)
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
								drawSpan(rowData, y, minX+x, minX+spanEnd, a)
								continue
							}
							drawSpan(rowData, y, minX+x, minX+x+1, a)
						}
						if spanA > 0 {
							drawSpan(rowData, y, minX+spanStart, minX+spanEnd, spanA)
						}
					} else if a > 0 {
						drawSpan(rowData, y, minX+x, minX+x+1, a)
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
					for x < limit && cellRow[x] == (denseCell{}) {
						x++
					}
					if spanA > 0 {
						drawSpan(rowData, y, minX+x0, minX+x, spanA)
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
							drawSpan(rowData, y, minX+x0, minX+x, a)
							continue
						}
						drawSpan(rowData, y, minX+x0, minX+x0+1, a)
					}
					if spanA > 0 {
						drawSpan(rowData, y, minX+spanStart, minX+x, spanA)
					}
				} else if a > 0 {
					drawSpan(rowData, y, minX+x0, minX+x0+1, a)
				}
			}
			if limit < w {
				if tailA := calcCoverage(cover<<(aaShift+1), rule); tailA > 0 {
					drawSpan(rowData, y, minX+limit, minX+w, tailA)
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
						drawSpan(rowData, y, minX+x, minX+spanEnd, a)
						continue
					}
					drawSpan(rowData, y, minX+x, minX+x+1, a)
				}
				if spanA > 0 {
					drawSpan(rowData, y, minX+spanStart, minX+spanEnd, spanA)
				}
			} else if a > 0 && x >= 0 && x < w {
				drawSpan(rowData, y, minX+x, minX+x+1, a)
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
