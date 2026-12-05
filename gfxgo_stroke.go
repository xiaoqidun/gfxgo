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

import "math"

// LineCap 定义描边端点线帽样式
type LineCap uint8

// 线帽样式枚举
const (
	CapButt LineCap = iota
	CapRound
	CapSquare
)

// LineJoin 定义描边拐角连接样式（支持SVG 2 MiterClip与Arcs，JoinArcs展开按斜接裁剪近似）
type LineJoin uint8

// 拐角连接样式枚举
const (
	JoinMiter LineJoin = iota
	JoinMiterClip
	JoinRound
	JoinBevel
	JoinArcs
)

// StrokeAlign 定义描边相对路径轮廓的对齐方式
type StrokeAlign uint8

// 描边对齐方式枚举
const (
	AlignCenter StrokeAlign = iota
	AlignInside
	AlignOutside
)

// StrokeStyle 描述高精度矢量描边样式，支持独立起止与虚线线帽及非缩放细线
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
}

// flatSubpath 保存离散后的单条子路径顶点序列、切向方向、绘制标记、端帽归属及闭合状态
type flatSubpath struct {
	points    []Point
	dir       Point
	closed    bool
	drawn     bool
	fromStart bool
	toEnd     bool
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
	dashed, err := dashSubpaths(flattenSubpaths(path, tol), offset, pattern)
	if err != nil {
		return path
	}
	var out PathBuilder
	for _, sp := range dashed {
		if len(sp.points) == 0 {
			continue
		}
		out.MoveTo(sp.points[0])
		if len(sp.points) == 1 {
			out.LineTo(sp.points[0])
			continue
		}
		for _, pt := range sp.points[1:] {
			out.LineTo(pt)
		}
		if sp.closed {
			out.Close()
		}
	}
	return out.Build()
}

// StrokePath 将任意路径按描边样式精确展开为闭合填充轮廓路径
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
	subpaths := flattenSubpaths(path, tol)
	pattern := normalizeDashes(style.Dashes)
	hasDash := len(pattern) > 0
	if hasDash {
		var err error
		subpaths, err = dashSubpaths(subpaths, style.DashOffset, pattern)
		if err != nil {
			return Path{}, err
		}
	}
	halfW := style.Width * 0.5
	miter := style.effectiveMiterLimit()
	startCap := style.effectiveStartCap()
	endCap := style.effectiveEndCap()
	dashCap := style.effectiveDashCap()
	var out PathBuilder
	for _, sp := range subpaths {
		pts := compactPolyline(sp.points, sp.closed)
		if len(pts) == 0 {
			continue
		}
		sc, ec := startCap, endCap
		if hasDash {
			if !sp.fromStart {
				sc = dashCap
			}
			if !sp.toEnd {
				ec = dashCap
			}
		}
		if len(pts) == 1 {
			if sp.drawn {
				emitDegenerateCap(&out, pts[0], sp.dir, sp.closed, halfW, sc, ec)
			}
			continue
		}
		if sp.closed && len(pts) >= 2 {
			strokeClosedPolyline(&out, pts, halfW, miter, style.Join, tol)
			continue
		}
		strokeOpenPolyline(&out, pts, halfW, miter, sc, ec, style.Join, tol)
	}
	return out.Build(), nil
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

// dashSubpaths 对离散子路径执行精确虚线切分，支持零长点画段与闭合接缝连续合并
// 入参: subpaths 离散子路径列表, offset 起始偏移（允许负值）, pattern 规范化偶数长虚线数组
// 返回: []flatSubpath 切分后的子路径列表, error 坐标非法错误
func dashSubpaths(subpaths []flatSubpath, offset float64, pattern []float64) ([]flatSubpath, error) {
	period := 0.0
	for _, v := range pattern {
		period += v
	}
	if period <= 0 || math.IsNaN(period) || math.IsInf(period, 0) {
		return subpaths, nil
	}
	startOff := math.Mod(offset, period)
	if math.IsNaN(startOff) || math.IsInf(startOff, 0) {
		startOff = 0
	}
	if startOff < 0 {
		startOff += period
	}
	var out []flatSubpath
	for _, sp := range subpaths {
		pts := sp.points
		if len(pts) == 0 {
			continue
		}
		idx := 0
		rem := startOff
		for rem > 0 && rem >= pattern[idx] {
			rem -= pattern[idx]
			idx = (idx + 1) % len(pattern)
		}
		if len(pts) == 1 || (len(pts) == 2 && pts[0].Dist(pts[1]) <= DefaultEpsilon) {
			if sp.drawn && idx%2 == 0 {
				out = append(out, flatSubpath{points: []Point{pts[0]}, closed: sp.closed, drawn: true, fromStart: !sp.closed, toEnd: !sp.closed})
			}
			continue
		}
		if sp.closed && pts[len(pts)-1].Dist(pts[0]) > DefaultEpsilon {
			pts = append(append([]Point(nil), pts...), pts[0])
		}
		dashLeft := pattern[idx] - rem
		var spOut []flatSubpath
		var run []Point
		var runDir Point
		runFromStart := false
		flush := func(toEnd bool) {
			if len(run) > 0 {
				spOut = append(spOut, flatSubpath{points: run, dir: runDir, drawn: true, fromStart: runFromStart, toEnd: toEnd})
				run = nil
				runFromStart = false
			}
		}
		for i := 0; i+1 < len(pts); i++ {
			a, b := pts[i], pts[i+1]
			segLen := a.Dist(b)
			if math.IsNaN(segLen) || math.IsInf(segLen, 0) {
				return nil, ErrInvalid
			}
			if segLen <= DefaultEpsilon {
				continue
			}
			segDir := Point{X: (b.X - a.X) / segLen, Y: (b.Y - a.Y) / segLen}
			for pos := 0.0; ; {
				for dashLeft <= 0 {
					if pattern[idx] == 0 && idx%2 == 0 && len(run) == 0 {
						atStart := !sp.closed && i == 0 && pos <= DefaultEpsilon
						atEnd := !sp.closed && i+2 == len(pts) && pos >= segLen-DefaultEpsilon
						spOut = append(spOut, flatSubpath{points: []Point{a.Lerp(b, pos/segLen)}, dir: segDir, drawn: true, fromStart: atStart, toEnd: atEnd})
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
					if len(run) == 0 {
						run = append(run, a.Lerp(b, pos/segLen))
						runDir = segDir
						runFromStart = !sp.closed && i == 0 && pos <= DefaultEpsilon
					}
					endPt := a.Lerp(b, (pos+step)/segLen)
					if endPt.Dist(run[len(run)-1]) > DefaultEpsilon {
						run = append(run, endPt)
					}
				}
				pos += step
				dashLeft -= step
			}
		}
		flush(!sp.closed)
		if sp.closed && len(spOut) > 0 {
			first, last := &spOut[0], &spOut[len(spOut)-1]
			if first.points[0].Dist(pts[0]) <= DefaultEpsilon && last.points[len(last.points)-1].Dist(pts[0]) <= DefaultEpsilon {
				if len(spOut) == 1 {
					if len(first.points) > 1 {
						first.closed = true
					}
				} else {
					merged := make([]Point, 0, len(last.points)+len(first.points)-1)
					merged = append(merged, last.points[:len(last.points)-1]...)
					merged = append(merged, first.points...)
					first.points = merged
					spOut = spOut[:len(spOut)-1]
				}
			}
		}
		out = append(out, spOut...)
	}
	return out, nil
}

// flattenSubpaths 按容差离散路径内所有子路径并保留各子路径开闭状态
// 入参: path 源路径, tol 容差
// 返回: []flatSubpath 子路径列表
func flattenSubpaths(path Path, tol float64) []flatSubpath {
	var subs []flatSubpath
	var cur *flatSubpath
	var last Point
	for seg := range path.Segments() {
		switch seg.Verb {
		case VerbMove:
			subs = append(subs, flatSubpath{points: []Point{seg.P0}})
			cur = &subs[len(subs)-1]
			last = seg.P0
		case VerbLine:
			if cur == nil {
				subs = append(subs, flatSubpath{points: []Point{seg.P0}, drawn: true})
				cur = &subs[len(subs)-1]
			} else {
				cur.points = append(cur.points, seg.P0)
				cur.drawn = true
			}
			last = seg.P0
		case VerbQuad:
			if cur != nil {
				FlattenQuad(last, seg.P0, seg.P1, tol, func(p Point) { cur.points = append(cur.points, p) })
				cur.drawn = true
				last = seg.P1
			}
		case VerbCubic:
			if cur != nil {
				FlattenCubic(last, seg.P0, seg.P1, seg.P2, tol, func(p Point) { cur.points = append(cur.points, p) })
				cur.drawn = true
				last = seg.P2
			}
		case VerbConic:
			if cur != nil {
				FlattenConic(last, seg.P0, seg.P1, seg.Weight, tol, func(p Point) { cur.points = append(cur.points, p) })
				cur.drawn = true
				last = seg.P1
			}
		case VerbClose:
			if cur != nil {
				cur.closed = true
				cur.drawn = true
				if len(cur.points) > 0 {
					last = cur.points[0]
				}
			}
		}
	}
	return subs
}

// compactPolyline 剔除相邻重合顶点，闭合路径首尾重合时移除末点
// 入参: pts 原始顶点, closed 是否闭合
// 返回: []Point 清洗后的顶点
func compactPolyline(pts []Point, closed bool) []Point {
	if len(pts) == 0 {
		return nil
	}
	out := make([]Point, 0, len(pts))
	for _, p := range pts {
		if len(out) == 0 || out[len(out)-1].Dist(p) > 1e-9 {
			out = append(out, p)
		}
	}
	if closed && len(out) > 1 && out[len(out)-1].Dist(out[0]) <= 1e-9 {
		out = out[:len(out)-1]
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
// 入参: out 输出构造器, pts 折线顶点, halfW 半线宽, miter 斜接限值, startCap 起点帽, endCap 终点帽, join 连接样式, tol 容差
func strokeOpenPolyline(out *PathBuilder, pts []Point, halfW, miter float64, startCap, endCap LineCap, join LineJoin, tol float64) {
	n := len(pts)
	left := make([]Point, 0, n*2)
	right := make([]Point, 0, n*2)
	dirs := make([]Point, n-1)
	norms := make([]Point, n-1)
	for i := range n - 1 {
		d := pts[i+1].Sub(pts[i]).Norm()
		dirs[i] = d
		norms[i] = Point{X: -d.Y, Y: d.X}
	}
	left = append(left, pts[0].Add(norms[0].Scale(halfW)))
	right = append(right, pts[0].Sub(norms[0].Scale(halfW)))
	for i := 1; i < n-1; i++ {
		appendStrokeJoin(&left, &right, pts[i], dirs[i-1], dirs[i], norms[i-1], norms[i], halfW, miter, join, tol)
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
}

// strokeClosedPolyline 展开闭合折线子路径的外环与内环偏移边界
// 入参: out 输出构造器, pts 闭合顶点, halfW 半线宽, miter 斜接限值, join 连接样式, tol 容差
func strokeClosedPolyline(out *PathBuilder, pts []Point, halfW, miter float64, join LineJoin, tol float64) {
	n := len(pts)
	dirs := make([]Point, n)
	norms := make([]Point, n)
	for i := range n {
		next := (i + 1) % n
		d := pts[next].Sub(pts[i]).Norm()
		dirs[i] = d
		norms[i] = Point{X: -d.Y, Y: d.X}
	}
	left := make([]Point, 0, n*2)
	right := make([]Point, 0, n*2)
	for i := range n {
		prev := (i + n - 1) % n
		appendStrokeJoin(&left, &right, pts[i], dirs[prev], dirs[i], norms[prev], norms[i], halfW, miter, join, tol)
	}
	if len(left) >= 2 {
		out.MoveTo(left[0])
		for i := 1; i < len(left); i++ {
			out.LineTo(left[i])
		}
		out.Close()
	}
	if len(right) >= 2 {
		out.MoveTo(right[len(right)-1])
		for i := len(right) - 2; i >= 0; i-- {
			out.LineTo(right[i])
		}
		out.Close()
	}
}

// appendStrokeJoin 在相邻两段折线拐点处分别生成外侧连接与内侧折点
// 入参: left 左侧链指针, right 右侧链指针, pivot 拐点, d0 入段单位方向, d1 出段单位方向, n0 入段法线, n1 出段法线, halfW 半线宽, miter 斜接上限, join 连接样式, tol 容差
func appendStrokeJoin(left, right *[]Point, pivot, d0, d1, n0, n1 Point, halfW, miter float64, join LineJoin, tol float64) {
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
			appendArcPoints(left, pivot, n0, n1, halfW, false, tol)
			*right = append(*right, r0, pivot, r1)
			return
		}
		*left = append(*left, l0, l1)
		*right = append(*right, r0, r1)
		return
	}
	if cross < 0 {
		appendOuterJoin(left, pivot, d0, d1, n0, n1, l0, l1, halfW, miter, join, true, tol)
		*right = append(*right, r0, pivot, r1)
		return
	}
	*left = append(*left, l0, pivot, l1)
	appendOuterJoin(right, pivot, d0, d1, n0.Scale(-1), n1.Scale(-1), r0, r1, halfW, miter, join, false, tol)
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
			if dist <= limit+1e-9 {
				*dst = append(*dst, inter, p1)
				return
			}
			if join == JoinMiterClip || join == JoinArcs {
				bis := n0.Add(n1).Norm()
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
		var pts []Point
		appendArcPoints(&pts, pivot, n0, n1, halfW, false, tol)
		for _, pt := range pts {
			out.LineTo(pt)
		}
		out.LineTo(to)
	default:
		out.LineTo(to)
	}
}

// appendArcPoints 沿圆心从法线n0向n1按弦高容差插入中间圆弧点
// 入参: dst 目标链指针, center 圆心, n0 起始单位法线, n1 终止单位法线, radius 半径, cw 是否按正角度方向旋转, tol 容差
func appendArcPoints(dst *[]Point, center, n0, n1 Point, radius float64, cw bool, tol float64) {
	a0 := math.Atan2(n0.Y, n0.X)
	a1 := math.Atan2(n1.Y, n1.X)
	da := a1 - a0
	if cw {
		for da <= 0 {
			da += 2 * math.Pi
		}
	} else {
		for da >= 0 {
			da -= 2 * math.Pi
		}
	}
	if math.Abs(da) > math.Pi+1e-6 && math.Abs(math.Abs(da)-math.Pi) > 1e-4 {
		if cw {
			da -= 2 * math.Pi
		} else {
			da += 2 * math.Pi
		}
	}
	maxAngle := math.Pi / 6
	if radius > tol && tol > 0 {
		c := max(1-tol/radius, -1)
		maxAngle = 2 * math.Acos(c)
		if maxAngle < 0.05 {
			maxAngle = 0.05
		}
	}
	steps := max(int(math.Ceil(math.Abs(da)/maxAngle)), 1)
	if steps > 64 {
		steps = 64
	}
	for i := 1; i < steps; i++ {
		ang := a0 + da*float64(i)/float64(steps)
		s, c := math.Sincos(ang)
		*dst = append(*dst, Point{X: center.X + radius*c, Y: center.Y + radius*s})
	}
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
