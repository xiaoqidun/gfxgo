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
	"math"
	"sync"
)

// 线帽样式枚举
const (
	CapButt LineCap = iota
	CapRound
	CapSquare
)

// 拐角连接样式枚举
const (
	JoinMiter LineJoin = iota
	JoinMiterClip
	JoinRound
	JoinBevel
	JoinArcs
)

// 描边对齐方式枚举
const (
	AlignCenter StrokeAlign = iota
	AlignInside
	AlignOutside
)

// strokeScratchPool 复用描边临时工作区，大幅降低高密度矢量渲染堆分配与GC压力
var strokeScratchPool = sync.Pool{
	New: func() any {
		return &strokeScratch{
			flatPts:  make([]Point, 0, 256),
			subs:     make([]flatSubpath, 0, 16),
			dashPts:  make([]Point, 0, 512),
			dashSubs: make([]flatSubpath, 0, 64),
			compact:  make([]Point, 0, 128),
			left:     make([]Point, 0, 256),
			right:    make([]Point, 0, 256),
			dirs:     make([]Point, 0, 128),
			norms:    make([]Point, 0, 128),
			lens:     make([]float64, 0, 128),
		}
	},
}

// LineCap 定义描边端点线帽样式
type LineCap uint8

// LineJoin 定义描边拐角连接样式（支持SVG 2 MiterClip与Arcs，JoinArcs展开按斜接裁剪近似）
type LineJoin uint8

// StrokeAlign 定义描边相对路径轮廓的对齐方式
type StrokeAlign uint8

// StrokeStyle 描述高精度矢量描边样式，支持独立起止与虚线线帽、非缩放细线及可选非等比笔刷矩阵
type StrokeStyle struct {
	Width      float64
	MiterLimit *float64
	Cap        LineCap
	StartCap   *LineCap
	EndCap     *LineCap
	DashCap    *LineCap
	Join       LineJoin
	Align      StrokeAlign
	Hairline   bool
	DashOffset float64
	Dashes     []float64
	Tolerance  float64
	PenMatrix  Matrix
}

// flatSubpath 保存离散后的单条子路径在平铺顶点缓冲中的区间、切向方向、绘制标记、端帽归属及闭合状态
type flatSubpath struct {
	start     int
	count     int
	dir       Point
	closed    bool
	drawn     bool
	fromStart bool
	toEnd     bool
}

// strokeScratch 复用描边与虚线展开期间的全部中间切片缓冲以消除热路径堆分配
type strokeScratch struct {
	flatPts   []Point
	subs      []flatSubpath
	dashPts   []Point
	dashSubs  []flatSubpath
	closedPts []Point
	compact   []Point
	left      []Point
	right     []Point
	dirs      []Point
	norms     []Point
	lens      []float64
}

// DashPath 按虚线序列与起始偏移将路径切分为离散实线段路径，奇数长度虚线自动重复一遍
// 入参: path 源路径, offset 起始偏移（允许负值）, dashes 虚线交替长度数组, tol 离散容差
// 返回: Path 虚线切分后的路径
func DashPath(path Path, offset float64, dashes []float64, tol float64) Path {
	if path.Empty() || len(dashes) == 0 {
		return path
	}
	pattern := normalizeDashes(dashes)
	if len(pattern) == 0 {
		return path
	}
	if tol <= 0 {
		tol = DefaultTolerance
	}
	sc := acquireStrokeScratch()
	defer releaseStrokeScratch(sc)
	flattenSubpathsInto(path, tol, &sc.subs, &sc.flatPts)
	dashed, ptsBuf, err := dashSubpathsInto(sc.subs, sc.flatPts, offset, pattern, sc)
	if err != nil {
		return path
	}
	var out PathBuilder
	out.grow(len(ptsBuf)+len(dashed)*2, len(ptsBuf)+len(dashed))
	for _, sp := range dashed {
		if sp.count == 0 {
			continue
		}
		pts := ptsBuf[sp.start : sp.start+sp.count]
		out.MoveTo(pts[0])
		if len(pts) == 1 {
			out.LineTo(pts[0])
			continue
		}
		for _, pt := range pts[1:] {
			out.LineTo(pt)
		}
		if sp.closed {
			out.Close()
		}
	}
	return out.takePath()
}

// StrokePath 将任意路径按描边样式精确展开为闭合填充轮廓路径，style.Hairline仅在渲染管线生效
// 入参: path 源路径, style 描边样式
// 返回: Path 闭合轮廓路径, error 参数错误
func StrokePath(path Path, style StrokeStyle) (Path, error) {
	if path.Empty() {
		return Path{}, nil
	}
	if math.IsNaN(style.Width) || math.IsInf(style.Width, 0) || style.Width <= 0 {
		return Path{}, ErrInvalid
	}
	tol := style.Tolerance
	if tol <= 0 {
		tol = max(DefaultTolerance*0.5, style.Width*0.01)
		if tol > 0.25 {
			tol = 0.25
		}
	}
	if !style.PenMatrix.IsZero() && !style.PenMatrix.IsIdentity() {
		inv, ok := style.PenMatrix.Invert()
		if !ok {
			return Path{}, nil
		}
		local := style
		local.PenMatrix = Matrix{}
		local.Tolerance = tol / max(style.PenMatrix.MaxScale(), 1e-6)
		outlined, err := StrokePath(path.Transform(inv), local)
		if err != nil || outlined.Empty() {
			return Path{}, err
		}
		return outlined.Transform(style.PenMatrix), nil
	}
	if style.Align == AlignInside || style.Align == AlignOutside {
		wide := style
		wide.Width = style.Width * 2
		wide.Align = AlignCenter
		expanded, err := StrokePath(path, wide)
		if err != nil {
			return Path{}, err
		}
		if style.Align == AlignInside {
			return Combine(expanded, path, BoolIntersect, tol)
		}
		return Combine(expanded, path, BoolSubtract, tol)
	}
	sc := acquireStrokeScratch()
	defer releaseStrokeScratch(sc)
	flattenSubpathsInto(path, tol, &sc.subs, &sc.flatPts)
	subpaths, ptsBuf := sc.subs, sc.flatPts
	pattern := normalizeDashes(style.Dashes)
	hasDash := len(pattern) > 0
	if hasDash {
		var err error
		subpaths, ptsBuf, err = dashSubpathsInto(subpaths, ptsBuf, style.DashOffset, pattern, sc)
		if err != nil {
			return Path{}, err
		}
	}
	halfW := style.Width * 0.5
	miter := style.effectiveMiterLimit()
	startCap := style.effectiveStartCap()
	endCap := style.effectiveEndCap()
	dashCap := style.effectiveDashCap()
	capExtra := 2
	if startCap == CapRound || endCap == CapRound || dashCap == CapRound {
		capExtra = min(max(arcSteps(math.Pi, halfW, tol)*2, 4), 32)
	}
	estPts := len(ptsBuf)*2 + len(subpaths)*(capExtra+2)
	var out PathBuilder
	out.grow(estPts+len(subpaths)*2, estPts)
	for _, sp := range subpaths {
		pts := compactPolylineInto(ptsBuf[sp.start:sp.start+sp.count], sp.closed, sc.compact[:0])
		sc.compact = pts
		if len(pts) == 0 {
			continue
		}
		scCap, ecCap := startCap, endCap
		if hasDash {
			if !sp.fromStart {
				scCap = dashCap
			}
			if !sp.toEnd {
				ecCap = dashCap
			}
		}
		if len(pts) == 1 {
			if sp.drawn {
				emitDegenerateCap(&out, pts[0], sp.dir, sp.closed, halfW, scCap, ecCap)
			}
			continue
		}
		if sp.closed && len(pts) >= 2 {
			strokeClosedPolyline(&out, pts, halfW, miter, style.Join, tol, sc)
			continue
		}
		strokeOpenPolyline(&out, pts, halfW, miter, scCap, ecCap, style.Join, tol, sc)
	}
	return out.takePath(), nil
}

// acquireStrokeScratch 从复用池获取清空后的描边临时工作区
// 返回: *strokeScratch 临时工作区
func acquireStrokeScratch() *strokeScratch {
	sc := strokeScratchPool.Get().(*strokeScratch)
	sc.flatPts = sc.flatPts[:0]
	sc.subs = sc.subs[:0]
	sc.dashPts = sc.dashPts[:0]
	sc.dashSubs = sc.dashSubs[:0]
	sc.closedPts = sc.closedPts[:0]
	sc.compact = sc.compact[:0]
	sc.left = sc.left[:0]
	sc.right = sc.right[:0]
	sc.dirs = sc.dirs[:0]
	sc.norms = sc.norms[:0]
	sc.lens = sc.lens[:0]
	return sc
}

// releaseStrokeScratch 将描边临时工作区归还复用池并对超大临时缓冲限容防止内存常驻膨胀
// 入参: sc 临时工作区
func releaseStrokeScratch(sc *strokeScratch) {
	if cap(sc.flatPts) > 1<<15 {
		sc.flatPts = make([]Point, 0, 256)
	}
	if cap(sc.dashPts) > 1<<15 {
		sc.dashPts = make([]Point, 0, 512)
	}
	if cap(sc.subs) > 4096 {
		sc.subs = make([]flatSubpath, 0, 16)
	}
	if cap(sc.dashSubs) > 4096 {
		sc.dashSubs = make([]flatSubpath, 0, 64)
	}
	if cap(sc.closedPts) > 1<<14 {
		sc.closedPts = nil
	}
	if cap(sc.compact) > 1<<14 {
		sc.compact = make([]Point, 0, 128)
	}
	if cap(sc.left) > 1<<15 {
		sc.left = make([]Point, 0, 256)
	}
	if cap(sc.right) > 1<<15 {
		sc.right = make([]Point, 0, 256)
	}
	if cap(sc.dirs) > 1<<14 {
		sc.dirs = make([]Point, 0, 128)
	}
	if cap(sc.norms) > 1<<14 {
		sc.norms = make([]Point, 0, 128)
	}
	if cap(sc.lens) > 1<<14 {
		sc.lens = make([]float64, 0, 128)
	}
	strokeScratchPool.Put(sc)
}

// dashSubpathsInto 在复用工作区中对离散子路径执行精确虚线切分，支持零长点画段与闭合接缝连续合并
// 入参: subpaths 离散子路径列表, flatPts 源平铺顶点缓冲, offset 起始偏移（允许负值）, pattern 规范化偶数长虚线数组, sc 复用工作区
// 返回: []flatSubpath 切分后的子路径列表, []Point 切分顶点平铺缓冲, error 坐标非法错误
func dashSubpathsInto(subpaths []flatSubpath, flatPts []Point, offset float64, pattern []float64, sc *strokeScratch) ([]flatSubpath, []Point, error) {
	period := 0.0
	for _, v := range pattern {
		period += v
	}
	if period <= 0 || math.IsNaN(period) || math.IsInf(period, 0) {
		return subpaths, flatPts, nil
	}
	startOff := math.Mod(offset, period)
	if math.IsNaN(startOff) || math.IsInf(startOff, 0) {
		startOff = 0
	}
	if startOff < 0 {
		startOff += period
	}
	if startOff >= period {
		startOff = 0
	}
	outSubs := sc.dashSubs[:0]
	outPts := sc.dashPts[:0]
	for _, sp := range subpaths {
		if sp.count == 0 {
			continue
		}
		pts := flatPts[sp.start : sp.start+sp.count]
		idx := 0
		rem := startOff
		for rem > 0 && rem >= pattern[idx] {
			rem -= pattern[idx]
			idx = (idx + 1) % len(pattern)
		}
		if len(pts) == 1 || (len(pts) == 2 && pts[0].Dist(pts[1]) <= DefaultEpsilon) {
			if sp.drawn && idx%2 == 0 {
				pStart := len(outPts)
				outPts = append(outPts, pts[0])
				outSubs = append(outSubs, flatSubpath{start: pStart, count: 1, closed: sp.closed, drawn: true, fromStart: !sp.closed, toEnd: !sp.closed})
			}
			continue
		}
		if sp.closed && pts[len(pts)-1].Dist(pts[0]) > DefaultEpsilon {
			sc.closedPts = append(sc.closedPts[:0], pts...)
			sc.closedPts = append(sc.closedPts, pts[0])
			pts = sc.closedPts
		}
		dashLeft := pattern[idx] - rem
		spStart := len(outSubs)
		runStart := -1
		var runDir Point
		runFromStart := false
		flush := func(toEnd bool) {
			if runStart >= 0 && len(outPts) > runStart {
				outSubs = append(outSubs, flatSubpath{
					start:     runStart,
					count:     len(outPts) - runStart,
					dir:       runDir,
					drawn:     true,
					fromStart: runFromStart,
					toEnd:     toEnd,
				})
				runStart = -1
				runFromStart = false
			}
		}
		for i := 0; i+1 < len(pts); i++ {
			a, b := pts[i], pts[i+1]
			segLen := a.Dist(b)
			if segLen-segLen != 0 {
				return nil, nil, ErrInvalid
			}
			if segLen <= DefaultEpsilon {
				continue
			}
			invLen := 1 / segLen
			segDir := Point{X: (b.X - a.X) * invLen, Y: (b.Y - a.Y) * invLen}
			for pos := 0.0; ; {
				for dashLeft <= 0 {
					if pattern[idx] == 0 && idx%2 == 0 && runStart < 0 {
						atStart := !sp.closed && i == 0 && pos <= DefaultEpsilon
						atEnd := !sp.closed && i+2 == len(pts) && pos >= segLen-DefaultEpsilon
						pStart := len(outPts)
						outPts = append(outPts, a.Lerp(b, pos*invLen))
						outSubs = append(outSubs, flatSubpath{start: pStart, count: 1, dir: segDir, drawn: true, fromStart: atStart, toEnd: atEnd})
					}
					idx = (idx + 1) % len(pattern)
					dashLeft = pattern[idx]
					if idx%2 == 1 && dashLeft > 0 {
						flush(!sp.closed && i+2 == len(pts) && pos >= segLen-DefaultEpsilon)
					}
				}
				if pos >= segLen-DefaultEpsilon {
					break
				}
				step := min(dashLeft, segLen-pos)
				if pos+step == pos {
					break
				}
				if idx%2 == 0 {
					if runStart < 0 {
						runStart = len(outPts)
						outPts = append(outPts, a.Lerp(b, pos*invLen))
						runDir = segDir
						runFromStart = !sp.closed && i == 0 && pos <= DefaultEpsilon
					}
					endPt := a.Lerp(b, (pos+step)*invLen)
					prevPt := outPts[len(outPts)-1]
					ddx, ddy := endPt.X-prevPt.X, endPt.Y-prevPt.Y
					if ddx*ddx+ddy*ddy > DefaultEpsilon*DefaultEpsilon {
						outPts = append(outPts, endPt)
					}
				}
				pos += step
				dashLeft -= step
			}
		}
		flush(!sp.closed)
		spCount := len(outSubs) - spStart
		if sp.closed && spCount > 0 {
			first := &outSubs[spStart]
			last := &outSubs[len(outSubs)-1]
			firstPt := outPts[first.start]
			lastPt := outPts[last.start+last.count-1]
			if firstPt.Dist(pts[0]) <= DefaultEpsilon && lastPt.Dist(pts[0]) <= DefaultEpsilon {
				if spCount == 1 {
					if first.count > 1 {
						first.closed = true
					}
				} else {
					mStart := len(outPts)
					if last.count > 1 {
						outPts = append(outPts, outPts[last.start:last.start+last.count-1]...)
					}
					outPts = append(outPts, outPts[first.start:first.start+first.count]...)
					first.start = mStart
					first.count = len(outPts) - mStart
					outSubs = outSubs[:len(outSubs)-1]
				}
			}
		}
	}
	sc.dashSubs = outSubs
	sc.dashPts = outPts
	return outSubs, outPts, nil
}

// flattenSubpathsInto 按容差将路径内所有子路径离散写入平铺顶点缓冲并保留开闭状态
// 入参: path 源路径, tol 容差, subs 子路径区间切片指针, pts 平铺顶点缓冲指针
func flattenSubpathsInto(path Path, tol float64, subs *[]flatSubpath, pts *[]Point) {
	if path.Empty() {
		return
	}
	d := path.data
	sOut := (*subs)[:0]
	pOut := (*pts)[:0]
	curIdx := -1
	var last Point
	pi, wi := 0, 0
	for _, v := range d.verbs {
		switch v {
		case VerbMove:
			p0 := d.points[pi]
			pi++
			start := len(pOut)
			pOut = append(pOut, p0)
			sOut = append(sOut, flatSubpath{start: start, count: 1})
			curIdx = len(sOut) - 1
			last = p0
		case VerbLine:
			p0 := d.points[pi]
			pi++
			if curIdx < 0 {
				start := len(pOut)
				pOut = append(pOut, p0)
				sOut = append(sOut, flatSubpath{start: start, count: 1, drawn: true})
				curIdx = len(sOut) - 1
			} else {
				if sOut[curIdx].closed {
					start := len(pOut)
					pOut = append(pOut, last)
					sOut = append(sOut, flatSubpath{start: start, count: 1})
					curIdx = len(sOut) - 1
				}
				pOut = append(pOut, p0)
				sOut[curIdx].count++
				sOut[curIdx].drawn = true
			}
			last = p0
		case VerbQuad:
			p1, p2 := d.points[pi], d.points[pi+1]
			pi += 2
			if curIdx >= 0 {
				if sOut[curIdx].closed {
					start := len(pOut)
					pOut = append(pOut, last)
					sOut = append(sOut, flatSubpath{start: start, count: 1})
					curIdx = len(sOut) - 1
				}
				before := len(pOut)
				pOut = appendFlatQuad(pOut, last, p1, p2, tol)
				sOut[curIdx].count += len(pOut) - before
				sOut[curIdx].drawn = true
				last = p2
			}
		case VerbCubic:
			p1, p2, p3 := d.points[pi], d.points[pi+1], d.points[pi+2]
			pi += 3
			if curIdx >= 0 {
				if sOut[curIdx].closed {
					start := len(pOut)
					pOut = append(pOut, last)
					sOut = append(sOut, flatSubpath{start: start, count: 1})
					curIdx = len(sOut) - 1
				}
				before := len(pOut)
				pOut = appendFlatCubic(pOut, last, p1, p2, p3, tol)
				sOut[curIdx].count += len(pOut) - before
				sOut[curIdx].drawn = true
				last = p3
			}
		case VerbConic:
			p1, p2 := d.points[pi], d.points[pi+1]
			w := d.weights[wi]
			pi += 2
			wi++
			if curIdx >= 0 {
				if sOut[curIdx].closed {
					start := len(pOut)
					pOut = append(pOut, last)
					sOut = append(sOut, flatSubpath{start: start, count: 1})
					curIdx = len(sOut) - 1
				}
				before := len(pOut)
				FlattenConic(last, p1, p2, w, tol, func(p Point) { pOut = append(pOut, p) })
				sOut[curIdx].count += len(pOut) - before
				sOut[curIdx].drawn = true
				last = p2
			}
		case VerbClose:
			if curIdx >= 0 {
				sOut[curIdx].closed = true
				sOut[curIdx].drawn = true
				if sOut[curIdx].count > 0 {
					last = pOut[sOut[curIdx].start]
				}
			}
		}
	}
	*subs = sOut
	*pts = pOut
}

// compactPolylineInto 剔除相邻重合顶点并写入目标复用缓冲，闭合路径首尾重合时移除末点
// 入参: pts 原始顶点, closed 是否闭合, dst 目标复用缓冲
// 返回: []Point 清洗后的顶点
func compactPolylineInto(pts []Point, closed bool, dst []Point) []Point {
	if len(pts) == 0 {
		return dst[:0]
	}
	minX, maxX := pts[0].X, pts[0].X
	minY, maxY := pts[0].Y, pts[0].Y
	for _, p := range pts[1:] {
		if p.X < minX {
			minX = p.X
		}
		if p.X > maxX {
			maxX = p.X
		}
		if p.Y < minY {
			minY = p.Y
		}
		if p.Y > maxY {
			maxY = p.Y
		}
	}
	scale := max(max(math.Abs(minX), math.Abs(maxX)), max(math.Abs(minY), math.Abs(maxY)))
	eps := max(scale*1e-12, max(maxX-minX, maxY-minY)*1e-11)
	epsSq := eps * eps
	out := dst[:0]
	for _, p := range pts {
		if len(out) == 0 {
			out = append(out, p)
			continue
		}
		prev := out[len(out)-1]
		dx, dy := p.X-prev.X, p.Y-prev.Y
		if dx*dx+dy*dy > epsSq {
			out = append(out, p)
		}
	}
	if closed {
		for len(out) > 1 {
			last, first := out[len(out)-1], out[0]
			dx, dy := last.X-first.X, last.Y-first.Y
			if dx*dx+dy*dy > epsSq {
				break
			}
			out = out[:len(out)-1]
		}
	}
	return out
}

// emitDegenerateCap 为零长退化子路径生成符合标准的圆帽或方帽闭合轮廓
// 入参: out 输出路径构造器, center 中心点, dir 可选切向单位方向, closed 是否闭合退化路径, halfW 半线宽, startCap 起点帽, endCap 终点帽
func emitDegenerateCap(out *PathBuilder, center, dir Point, closed bool, halfW float64, startCap, endCap LineCap) {
	if startCap == CapRound || endCap == CapRound {
		out.AddCircle(center, halfW)
		return
	}
	if startCap == CapSquare || endCap == CapSquare {
		if dir.LenSq() > 1e-12 {
			u := dir.Scale(halfW)
			v := Point{X: -dir.Y * halfW, Y: dir.X * halfW}
			out.MoveTo(center.Sub(u).Sub(v))
			out.LineTo(center.Add(u).Sub(v))
			out.LineTo(center.Add(u).Add(v))
			out.LineTo(center.Sub(u).Add(v))
			out.Close()
			return
		}
		if !closed {
			out.AddRect(Rect{Min: Point{X: center.X - halfW, Y: center.Y - halfW}, Max: Point{X: center.X + halfW, Y: center.Y + halfW}})
		}
	}
}

// strokeOpenPolyline 展开开放折线子路径的左右偏移边界、拐角连接与起止线帽
// 入参: out 输出构造器, pts 折线顶点, halfW 半线宽, miter 斜接限值, startCap 起点帽, endCap 终点帽, join 连接样式, tol 容差, sc 复用工作区
func strokeOpenPolyline(out *PathBuilder, pts []Point, halfW, miter float64, startCap, endCap LineCap, join LineJoin, tol float64, sc *strokeScratch) {
	n := len(pts)
	left := sc.left[:0]
	right := sc.right[:0]
	dirs := sc.dirs[:0]
	norms := sc.norms[:0]
	lens := sc.lens[:0]
	for i := range n - 1 {
		v := pts[i+1].Sub(pts[i])
		segLen := v.Len()
		d := Point{}
		if segLen > 0 {
			d = v.Scale(1 / segLen)
		}
		dirs = append(dirs, d)
		norms = append(norms, Point{X: -d.Y, Y: d.X})
		lens = append(lens, segLen)
	}
	left = append(left, pts[0].Add(norms[0].Scale(halfW)))
	right = append(right, pts[0].Sub(norms[0].Scale(halfW)))
	for i := 1; i < n-1; i++ {
		appendStrokeJoin(&left, &right, pts[i], dirs[i-1], dirs[i], norms[i-1], norms[i], halfW, miter, lens[i-1], lens[i], join, tol)
	}
	lastNorm := norms[n-2]
	left = append(left, pts[n-1].Add(lastNorm.Scale(halfW)))
	right = append(right, pts[n-1].Sub(lastNorm.Scale(halfW)))
	out.MoveTo(left[0])
	for i := 1; i < len(left); i++ {
		out.LineTo(left[i])
	}
	emitLineCap(out, pts[n-1], dirs[n-2], left[len(left)-1], right[len(right)-1], halfW, endCap, tol)
	for i := len(right) - 1; i >= 0; i-- {
		out.LineTo(right[i])
	}
	emitLineCap(out, pts[0], dirs[0].Scale(-1), right[0], left[0], halfW, startCap, tol)
	out.Close()
	sc.left, sc.right, sc.dirs, sc.norms, sc.lens = left, right, dirs, norms, lens
}

// strokeClosedPolyline 展开闭合折线子路径的外环与内环偏移边界
// 入参: out 输出构造器, pts 闭合顶点, halfW 半线宽, miter 斜接限值, join 连接样式, tol 容差, sc 复用工作区
func strokeClosedPolyline(out *PathBuilder, pts []Point, halfW, miter float64, join LineJoin, tol float64, sc *strokeScratch) {
	n := len(pts)
	dirs := sc.dirs[:0]
	norms := sc.norms[:0]
	lens := sc.lens[:0]
	for i := range n {
		next := (i + 1) % n
		v := pts[next].Sub(pts[i])
		segLen := v.Len()
		d := Point{}
		if segLen > 0 {
			d = v.Scale(1 / segLen)
		}
		dirs = append(dirs, d)
		norms = append(norms, Point{X: -d.Y, Y: d.X})
		lens = append(lens, segLen)
	}
	left := sc.left[:0]
	right := sc.right[:0]
	for i := range n {
		prev := (i + n - 1) % n
		appendStrokeJoin(&left, &right, pts[i], dirs[prev], dirs[i], norms[prev], norms[i], halfW, miter, lens[prev], lens[i], join, tol)
	}
	if len(left) >= 2 {
		out.MoveTo(left[0])
		for i := 1; i < len(left); i++ {
			out.LineTo(left[i])
		}
		out.Close()
	}
	if n > 2 && len(right) >= 2 {
		out.MoveTo(right[len(right)-1])
		for i := len(right) - 2; i >= 0; i-- {
			out.LineTo(right[i])
		}
		out.Close()
	}
	sc.left, sc.right, sc.dirs, sc.norms, sc.lens = left, right, dirs, norms, lens
}

// appendStrokeJoin 在相邻两段折线拐点处分别生成外侧连接与内侧折点
// 入参: left 左侧链指针, right 右侧链指针, pivot 拐点, d0 入段单位方向, d1 出段单位方向, n0 入段法线, n1 出段法线, halfW 半线宽, miter 斜接上限, len0 入段长, len1 出段长, join 连接样式, tol 容差
func appendStrokeJoin(left, right *[]Point, pivot, d0, d1, n0, n1 Point, halfW, miter, len0, len1 float64, join LineJoin, tol float64) {
	cross := d0.Cross(d1)
	l0, l1 := pivot.Add(n0.Scale(halfW)), pivot.Add(n1.Scale(halfW))
	r0, r1 := pivot.Sub(n0.Scale(halfW)), pivot.Sub(n1.Scale(halfW))
	if math.Abs(cross) <= 1e-9 {
		if d0.Dot(d1) > 0 {
			*left = append(*left, l1)
			*right = append(*right, r1)
			return
		}
		if join == JoinRound {
			*left = append(*left, l0)
			appendArcPoints(left, pivot, n0, n1, halfW, false, tol)
			*left = append(*left, l1)
			*right = append(*right, r0, pivot, r1)
			return
		}
		if (join == JoinMiterClip || join == JoinArcs) && miter >= 1 {
			ext := d0.Scale(miter * halfW)
			*left = append(*left, l0, l0.Add(ext), l1.Add(ext), l1)
			*right = append(*right, r0, pivot, r1)
			return
		}
		*left = append(*left, l0, l1)
		*right = append(*right, r0, r1)
		return
	}
	if cross < 0 {
		appendOuterJoin(left, pivot, d0, d1, n0, n1, l0, l1, halfW, miter, join, false, tol)
		appendInnerJoin(right, pivot, d0, d1, r0, r1, halfW, len0, len1)
		return
	}
	appendInnerJoin(left, pivot, d0, d1, l0, l1, halfW, len0, len1)
	appendOuterJoin(right, pivot, d0, d1, n0.Scale(-1), n1.Scale(-1), r0, r1, halfW, miter, join, true, tol)
}

// appendInnerJoin 在安全段长范围内输出精确内斜接交点以消除曲线内侧自相交，超限时回退折返拐点防露白
// 入参: dst 目标链指针, pivot 拐点, d0 入方向, d1 出方向, p0 入偏移点, p1 出偏移点, halfW 半线宽, len0 入段长, len1 出段长
func appendInnerJoin(dst *[]Point, pivot, d0, d1, p0, p1 Point, halfW, len0, len1 float64) {
	dot := d0.Dot(d1)
	absCross := math.Abs(d0.Cross(d1))
	if dot > -0.999 && absCross > 1e-12 {
		back := halfW * (1 - dot) / absCross
		if back > 0 && back <= 0.49*min(len0, len1) {
			*dst = append(*dst, p0.Sub(d0.Scale(back)).Lerp(p1.Add(d1.Scale(back)), 0.5))
			return
		}
	}
	*dst = append(*dst, p0, pivot, p1)
}

// appendOuterJoin 生成拐角外侧的Miter/MiterClip/Round/Bevel/Arcs顶点序列
// 入参: dst 目标链指针, pivot 拐点, d0 入方向, d1 出方向, n0 外侧入法线, n1 外侧出法线, p0 入偏移点, p1 出偏移点, halfW 半线宽, miter 斜接上限, join 样式, cw 弧向, tol 容差
func appendOuterJoin(dst *[]Point, pivot, d0, d1, n0, n1, p0, p1 Point, halfW, miter float64, join LineJoin, cw bool, tol float64) {
	*dst = append(*dst, p0)
	switch join {
	case JoinBevel:
		*dst = append(*dst, p1)
	case JoinRound:
		appendArcPoints(dst, pivot, n0, n1, halfW, cw, tol)
		*dst = append(*dst, p1)
	default:
		denom := d0.Cross(d1)
		if math.Abs(denom) > 1e-12 {
			t := p1.Sub(p0).Cross(d1) / denom
			inter := p0.Add(d0.Scale(t))
			dist := inter.Dist(pivot)
			limit := miter * halfW
			if dist <= limit*(1+1e-9) {
				*dst = append(*dst, inter, p1)
				return
			}
			if (join == JoinMiterClip || join == JoinArcs) && miter >= 1 {
				bis := d0.Sub(d1).Norm()
				if bis.LenSq() > 1e-12 {
					clipOrigin := pivot.Add(bis.Scale(limit))
					clipDir := Point{X: -bis.Y, Y: bis.X}
					if c0, ok := intersectLines(p0, d0, clipOrigin, clipDir); ok {
						*dst = append(*dst, c0)
					}
					if c1, ok := intersectLines(p1, d1, clipOrigin, clipDir); ok {
						*dst = append(*dst, c1)
					}
					*dst = append(*dst, p1)
					return
				}
			}
		}
		*dst = append(*dst, p1)
	}
}

// emitLineCap 在开放子路径末端写出Butt/Square/Round线帽几何
// 入参: out 输出构造器, pivot 端点, dir 沿线段向外单位方向, from 起始偏移点, to 结束偏移点, halfW 半线宽, capStyle 线帽样式, tol 容差
func emitLineCap(out *PathBuilder, pivot, dir, from, to Point, halfW float64, capStyle LineCap, tol float64) {
	switch capStyle {
	case CapSquare:
		ext := dir.Scale(halfW)
		out.LineTo(from.Add(ext))
		out.LineTo(to.Add(ext))
		out.LineTo(to)
	case CapRound:
		n0 := from.Sub(pivot).Norm()
		n1 := to.Sub(pivot).Norm()
		emitArcToBuilder(out, pivot, n0, n1, halfW, false, tol)
		out.LineTo(to)
	default:
		out.LineTo(to)
	}
}

// emitArcToBuilder 沿圆心从法线n0向n1以复数旋转递推向PathBuilder写入中间圆弧点
// 入参: out 输出路径构造器, center 圆心, n0 起始单位法线, n1 终止单位法线, radius 半径, cw 是否按正角度方向旋转, tol 容差
func emitArcToBuilder(out *PathBuilder, center, n0, n1 Point, radius float64, cw bool, tol float64) {
	da, steps := computeArcSweep(n0, n1, radius, cw, tol)
	if steps <= 1 {
		return
	}
	sinD, cosD := math.Sincos(da / float64(steps))
	vx, vy := radius*n0.X, radius*n0.Y
	for i := 1; i < steps; i++ {
		vx, vy = vx*cosD-vy*sinD, vx*sinD+vy*cosD
		out.LineTo(Point{X: center.X + vx, Y: center.Y + vy})
	}
}

// appendArcPoints 沿圆心从法线n0向n1以复数旋转递推插入中间圆弧点
// 入参: dst 目标链指针, center 圆心, n0 起始单位法线, n1 终止单位法线, radius 半径, cw 是否按正角度方向旋转, tol 容差
func appendArcPoints(dst *[]Point, center, n0, n1 Point, radius float64, cw bool, tol float64) {
	da, steps := computeArcSweep(n0, n1, radius, cw, tol)
	if steps <= 1 {
		return
	}
	sinD, cosD := math.Sincos(da / float64(steps))
	vx, vy := radius*n0.X, radius*n0.Y
	for i := 1; i < steps; i++ {
		vx, vy = vx*cosD-vy*sinD, vx*sinD+vy*cosD
		*dst = append(*dst, Point{X: center.X + vx, Y: center.Y + vy})
	}
}

// computeArcSweep 通过点积与叉积单次Atan2计算从法线n0到n1的扫掠角与分段步数
// 入参: n0 起始单位法线, n1 终止单位法线, radius 半径, cw 是否按正角度方向旋转, tol 容差
// 返回: float64 扫掠角, int 分段步数
func computeArcSweep(n0, n1 Point, radius float64, cw bool, tol float64) (float64, int) {
	dot := n0.X*n1.X + n0.Y*n1.Y
	cross := n0.X*n1.Y - n0.Y*n1.X
	da := math.Atan2(cross, dot)
	if cw {
		if da <= 0 {
			da += 2 * math.Pi
		}
		if da > 2*math.Pi-1e-9 {
			da = 0
		}
	} else {
		if da >= 0 {
			da -= 2 * math.Pi
		}
		if da < -2*math.Pi+1e-9 {
			da = 0
		}
	}
	return da, arcSteps(math.Abs(da), radius, tol)
}

// arcSteps 根据圆弧扫掠角、半径与弦高容差计算圆弧离散步数
// 入参: sweepAbs 绝对扫掠角, radius 半径, tol 弦高容差
// 返回: int 分段步数
func arcSteps(sweepAbs, radius, tol float64) int {
	maxAngle := math.Pi / 6
	if radius > tol && tol > 0 {
		ratio := tol / radius
		if ratio < 1e-12 {
			maxAngle = 2 * math.Sqrt(2*ratio)
		} else {
			maxAngle = 2 * math.Acos(max(1-ratio, -1))
		}
	}
	if !(maxAngle > 0) {
		return 1
	}
	f := math.Ceil(sweepAbs / maxAngle)
	if !math.IsInf(f, 0) && !math.IsNaN(f) && f >= 1 && f < float64(math.MaxInt32) {
		return int(f)
	}
	if f >= float64(math.MaxInt32) {
		return math.MaxInt32
	}
	return 1
}

// intersectLines 求两条参数直线的交点，平行时返回false
// 入参: p0 直线1点, d0 直线1方向, p1 直线2点, d1 直线2方向
// 返回: Point 交点, bool 是否相交
func intersectLines(p0, d0, p1, d1 Point) (Point, bool) {
	den := d0.Cross(d1)
	if math.Abs(den) <= 1e-12 {
		return Point{}, false
	}
	t := p1.Sub(p0).Cross(d1) / den
	return p0.Add(d0.Scale(t)), true
}

// normalizeDashes 校验并规范化虚线序列，奇数长度自动翻倍，含非法值时返回nil
// 入参: dashes 原始虚线数组
// 返回: []float64 规范化偶数长虚线序列
func normalizeDashes(dashes []float64) []float64 {
	if len(dashes) == 0 {
		return nil
	}
	positive := false
	for _, v := range dashes {
		if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
			return nil
		}
		if v > 0 {
			positive = true
		}
	}
	if !positive {
		return nil
	}
	if len(dashes)%2 == 1 {
		out := make([]float64, len(dashes)*2)
		copy(out, dashes)
		copy(out[len(dashes):], dashes)
		return out
	}
	return dashes
}

// effectiveMiterLimit 返回有效斜接上限（未指定时默认4，非正值返回0）
// 返回: float64 有效斜接比值
func (s StrokeStyle) effectiveMiterLimit() float64 {
	if s.MiterLimit == nil {
		return 4
	}
	if *s.MiterLimit <= 0 || math.IsNaN(*s.MiterLimit) || math.IsInf(*s.MiterLimit, 0) {
		return 0
	}
	return *s.MiterLimit
}

// effectiveStartCap 返回起点线帽样式
// 返回: LineCap 起点线帽
func (s StrokeStyle) effectiveStartCap() LineCap {
	if s.StartCap != nil {
		return *s.StartCap
	}
	return s.Cap
}

// effectiveEndCap 返回终点线帽样式
// 返回: LineCap 终点线帽
func (s StrokeStyle) effectiveEndCap() LineCap {
	if s.EndCap != nil {
		return *s.EndCap
	}
	return s.Cap
}

// effectiveDashCap 返回虚线断点线帽样式
// 返回: LineCap 虚线线帽
func (s StrokeStyle) effectiveDashCap() LineCap {
	if s.DashCap != nil {
		return *s.DashCap
	}
	return s.Cap
}
