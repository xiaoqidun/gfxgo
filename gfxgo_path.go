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
	"fmt"
	"iter"
	"math"
	"strconv"
	"strings"
)

// 路径指令枚举
const (
	VerbMove Verb = iota
	VerbLine
	VerbQuad
	VerbCubic
	VerbConic
	VerbClose
)

// gaussLegendre5Nodes与gaussLegendre5Weights保存5点Gauss-Legendre求积在[-1,1]上的精确节点与权重
var (
	gaussLegendre5Nodes   = [5]float64{-0.9061798459386640, -0.5384693101056831, 0, 0.5384693101056831, 0.9061798459386640}
	gaussLegendre5Weights = [5]float64{0.23692688505618908, 0.47862867049936647, 0.5688888888888889, 0.47862867049936647, 0.23692688505618908}
)

// Verb 表示二维矢量路径指令类型
type Verb uint8

// Segment 表示单条解码后的路径段，按Verb解释P0/P1/P2及Weight
type Segment struct {
	Verb       Verb
	P0, P1, P2 Point
	Weight     float64
}

// pathData 保存不可变SoA扁平路径存储，零拷贝并发只读且带稳定资源标识与曲线存在标记
type pathData struct {
	id        uint64
	verbs     []Verb
	points    []Point
	weights   []float64
	bounds    Rect
	hasCurves bool
}

// smallPathData 将6点以内无权重的常见小路径（线段/三角形/矩形等）与pathData合并为单对象堆分配
type smallPathData struct {
	data   pathData
	verbs  [8]Verb
	points [6]Point
}

// Path 表示不可变二维矢量路径，支持并发只读共享与后端顶点缓存
type Path struct {
	data *pathData
}

// PathBuilder 提供低分配可变路径构造器，Build生成不可变Path并增量维护纯直线路径包围盒
type PathBuilder struct {
	verbs     []Verb
	points    []Point
	weights   []float64
	cur       Point
	start     Point
	bounds    Rect
	hasCur    bool
	hasBounds bool
	hasCurves bool
}

// svgPathParser 实现符合SVG语法的零分配数字与标志词法扫描器
type svgPathParser struct {
	s   string
	pos int
}

// trimSeg 保存待修剪子路径中的单条原生几何段及其精确弧长
type trimSeg struct {
	verb   Verb
	p0     Point
	p1     Point
	p2     Point
	p3     Point
	weight float64
	length float64
}

// ParseSVGPath 解析标准SVG 1.1/2路径d属性字符串为不可变Path
// 入参: d SVG路径文本
// 返回: Path 解析结果, error 语法错误
func ParseSVGPath(d string) (Path, error) {
	var b PathBuilder
	if n := len(d); n > 0 {
		est := max(n/12, 8)
		b.grow(est, est*2)
	}
	p := svgPathParser{s: d}
	var cmd byte
	var cur, start, lastCtrl Point
	var prevCmd byte
	for {
		p.skipSpace()
		if p.pos >= len(p.s) {
			break
		}
		ch := p.s[p.pos]
		if isASCIIAlpha(ch) {
			cmd = ch
			p.pos++
		} else if cmd == 0 {
			return Path{}, fmt.Errorf("%w: unexpected SVG path token %q", ErrInvalid, ch)
		} else if cmd == 'M' {
			cmd = 'L'
		} else if cmd == 'm' {
			cmd = 'l'
		}
		rel := cmd >= 'a' && cmd <= 'z'
		upper := cmd
		if rel {
			upper -= 32
		}
		switch upper {
		case 'M':
			x, y, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			pt := Point{X: x, Y: y}
			if rel && b.hasCur {
				pt = cur.Add(pt)
			}
			b.MoveTo(pt)
			cur, start, lastCtrl = pt, pt, pt
		case 'L':
			x, y, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			pt := Point{X: x, Y: y}
			if rel {
				pt = cur.Add(pt)
			}
			b.LineTo(pt)
			cur, lastCtrl = pt, pt
		case 'H':
			x, err := p.readFloat()
			if err != nil {
				return Path{}, err
			}
			if rel {
				x += cur.X
			}
			pt := Point{X: x, Y: cur.Y}
			b.LineTo(pt)
			cur, lastCtrl = pt, pt
		case 'V':
			y, err := p.readFloat()
			if err != nil {
				return Path{}, err
			}
			if rel {
				y += cur.Y
			}
			pt := Point{X: cur.X, Y: y}
			b.LineTo(pt)
			cur, lastCtrl = pt, pt
		case 'Q':
			x1, y1, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			x2, y2, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			c1, end := Point{X: x1, Y: y1}, Point{X: x2, Y: y2}
			if rel {
				c1, end = cur.Add(c1), cur.Add(end)
			}
			b.QuadTo(c1, end)
			cur, lastCtrl = end, c1
		case 'T':
			x, y, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			c1 := cur
			if prevCmd == 'Q' || prevCmd == 'q' || prevCmd == 'T' || prevCmd == 't' {
				c1 = cur.Scale(2).Sub(lastCtrl)
			}
			end := Point{X: x, Y: y}
			if rel {
				end = cur.Add(end)
			}
			b.QuadTo(c1, end)
			cur, lastCtrl = end, c1
		case 'C':
			x1, y1, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			x2, y2, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			x3, y3, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			c1, c2, end := Point{X: x1, Y: y1}, Point{X: x2, Y: y2}, Point{X: x3, Y: y3}
			if rel {
				c1, c2, end = cur.Add(c1), cur.Add(c2), cur.Add(end)
			}
			b.CubicTo(c1, c2, end)
			cur, lastCtrl = end, c2
		case 'S':
			x2, y2, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			x3, y3, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			c1 := cur
			if prevCmd == 'C' || prevCmd == 'c' || prevCmd == 'S' || prevCmd == 's' {
				c1 = cur.Scale(2).Sub(lastCtrl)
			}
			c2, end := Point{X: x2, Y: y2}, Point{X: x3, Y: y3}
			if rel {
				c2, end = cur.Add(c2), cur.Add(end)
			}
			b.CubicTo(c1, c2, end)
			cur, lastCtrl = end, c2
		case 'A':
			rx, ry, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			rot, err := p.readFloat()
			if err != nil {
				return Path{}, err
			}
			large, err := p.readFlag()
			if err != nil {
				return Path{}, err
			}
			sweep, err := p.readFlag()
			if err != nil {
				return Path{}, err
			}
			x, y, err := p.readPair()
			if err != nil {
				return Path{}, err
			}
			end := Point{X: x, Y: y}
			if rel {
				end = cur.Add(end)
			}
			b.ArcTo(rx, ry, rot, large, sweep, end)
			cur, lastCtrl = end, end
		case 'Z':
			b.Close()
			cur, lastCtrl = start, start
			prevCmd = cmd
			cmd = 0
			continue
		default:
			return Path{}, fmt.Errorf("%w: unsupported SVG path command %q", ErrInvalid, cmd)
		}
		prevCmd = cmd
	}
	return b.takePath(), nil
}

// computePathBounds 计算不可变路径的精确曲线包围盒
// 入参: d 路径数据
// 返回: Rect 紧密包围盒
func computePathBounds(d *pathData) Rect {
	var r Rect
	hasBounds := false
	var cur, start Point
	pi, wi := 0, 0
	for _, v := range d.verbs {
		switch v {
		case VerbMove:
			cur = d.points[pi]
			start = cur
			pi++
			if !hasBounds {
				r, hasBounds = Rect{Min: cur, Max: cur}, true
			} else {
				r = r.UnionPoint(cur)
			}
		case VerbLine:
			next := d.points[pi]
			pi++
			if !hasBounds {
				r, hasBounds = Rect{Min: next, Max: next}, true
			} else {
				r = r.UnionPoint(next)
			}
			cur = next
		case VerbQuad:
			d.hasCurves = true
			p1, p2 := d.points[pi], d.points[pi+1]
			pi += 2
			sub := QuadBounds(cur, p1, p2)
			if !hasBounds {
				r, hasBounds = sub, true
			} else {
				r = r.UnionPoint(sub.Min).UnionPoint(sub.Max)
			}
			cur = p2
		case VerbCubic:
			d.hasCurves = true
			p1, p2, p3 := d.points[pi], d.points[pi+1], d.points[pi+2]
			pi += 3
			sub := CubicBounds(cur, p1, p2, p3)
			if !hasBounds {
				r, hasBounds = sub, true
			} else {
				r = r.UnionPoint(sub.Min).UnionPoint(sub.Max)
			}
			cur = p3
		case VerbConic:
			d.hasCurves = true
			p1, p2 := d.points[pi], d.points[pi+1]
			w := d.weights[wi]
			pi += 2
			wi++
			sub := ConicBounds(cur, p1, p2, w)
			if !hasBounds {
				r, hasBounds = sub, true
			} else {
				r = r.UnionPoint(sub.Min).UnionPoint(sub.Max)
			}
			cur = p2
		case VerbClose:
			cur = start
		}
	}
	return r
}

// pathRectTransformed 判断经仿射矩阵变换后的路径是否为单个正面积轴对齐闭合矩形
// 入参: p 源路径, m 仿射变换矩阵
// 返回: Rect 轴对齐矩形, bool 是否为纯矩形
func pathRectTransformed(p Path, m Matrix) (Rect, bool) {
	if p.Empty() || !m.IsAffine() || p.Len() > 6 {
		return Rect{}, false
	}
	ident := m.IsIdentity()
	m0, m1, m2, m3, m4, m5 := m[0], m[1], m[2], m[3], m[4], m[5]
	var pts [5]Point
	n := 0
	closed := false
	d := p.data
	pi := 0
	for _, v := range d.verbs {
		switch v {
		case VerbMove:
			if n != 0 {
				return Rect{}, false
			}
			pt := d.points[pi]
			pi++
			if !ident {
				pt = Point{X: m0*pt.X + m1*pt.Y + m2, Y: m3*pt.X + m4*pt.Y + m5}
			}
			if !pt.Finite() {
				return Rect{}, false
			}
			pts[n] = pt
			n++
		case VerbLine:
			if closed || n == 0 || n >= 5 {
				return Rect{}, false
			}
			pt := d.points[pi]
			pi++
			if !ident {
				pt = Point{X: m0*pt.X + m1*pt.Y + m2, Y: m3*pt.X + m4*pt.Y + m5}
			}
			if !pt.Finite() {
				return Rect{}, false
			}
			pts[n] = pt
			n++
		case VerbClose:
			if n == 0 {
				return Rect{}, false
			}
			closed = true
		default:
			return Rect{}, false
		}
	}
	if n == 5 && pts[4].Dist(pts[0]) <= 1e-6 {
		n = 4
		closed = true
	}
	if !closed || n != 4 {
		return Rect{}, false
	}
	minX, maxX := pts[0].X, pts[0].X
	minY, maxY := pts[0].Y, pts[0].Y
	for i := 1; i < 4; i++ {
		minX = min(minX, pts[i].X)
		maxX = max(maxX, pts[i].X)
		minY = min(minY, pts[i].Y)
		maxY = max(maxY, pts[i].Y)
	}
	w, h := maxX-minX, maxY-minY
	if w <= 1e-9 || h <= 1e-9 {
		return Rect{}, false
	}
	eps := max(w, h) * 1e-6
	area2 := 0.0
	for i := range 4 {
		a, b := pts[i], pts[(i+1)%4]
		if math.Abs(a.X-b.X) > eps && math.Abs(a.Y-b.Y) > eps {
			return Rect{}, false
		}
		area2 += (a.X-minX)*(b.Y-minY) - (b.X-minX)*(a.Y-minY)
	}
	rectArea := w * h
	if math.Abs(math.Abs(area2)*0.5-rectArea) > rectArea*1e-6 {
		return Rect{}, false
	}
	return Rect{Min: Point{X: minX, Y: minY}, Max: Point{X: maxX, Y: maxY}}, true
}

// rectPath 构造单个轴对齐闭合矩形路径
// 入参: r 矩形范围
// 返回: Path 矩形路径
func rectPath(r Rect) Path {
	var b PathBuilder
	b.AddRect(r)
	return b.takePath()
}

// polygonPath 构造单个闭合多边形路径
// 入参: pts 顶点序列
// 返回: Path 多边形路径
func polygonPath(pts []Point) Path {
	if len(pts) < 3 {
		return Path{}
	}
	var b PathBuilder
	b.grow(len(pts)+1, len(pts))
	b.MoveTo(pts[0])
	for _, pt := range pts[1:] {
		b.LineTo(pt)
	}
	b.Close()
	return b.takePath()
}

// isASCIIAlpha 判断字节是否为ASCII英文字母
// 入参: c 待检字节
// 返回: bool 是否字母
func isASCIIAlpha(c byte) bool {
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
}

// trimSegSpeed 计算原生曲线段在参数t处的切线速度标量||C'(t)||
// 入参: seg 原生几何段指针, t 参数[0,1]
// 返回: float64 速度标量
func trimSegSpeed(seg *trimSeg, t float64) float64 {
	var dx, dy float64
	switch seg.verb {
	case VerbQuad:
		u := 1 - t
		dx = 2 * (u*(seg.p1.X-seg.p0.X) + t*(seg.p2.X-seg.p1.X))
		dy = 2 * (u*(seg.p1.Y-seg.p0.Y) + t*(seg.p2.Y-seg.p1.Y))
	case VerbCubic:
		u := 1 - t
		uu, ut, tt := u*u, 2*u*t, t*t
		dx = 3 * (uu*(seg.p1.X-seg.p0.X) + ut*(seg.p2.X-seg.p1.X) + tt*(seg.p3.X-seg.p2.X))
		dy = 3 * (uu*(seg.p1.Y-seg.p0.Y) + ut*(seg.p2.Y-seg.p1.Y) + tt*(seg.p3.Y-seg.p2.Y))
	case VerbConic:
		u := 1 - t
		w := seg.weight
		uu, ut, tt := u*u, u*t, t*t
		den := uu + 2*ut*w + tt
		if math.Abs(den) <= 1e-18 {
			return 0
		}
		scale := 2.0 / (den * den)
		dx = (uu*w*(seg.p1.X-seg.p0.X) + ut*(seg.p2.X-seg.p0.X) + tt*w*(seg.p2.X-seg.p1.X)) * scale
		dy = (uu*w*(seg.p1.Y-seg.p0.Y) + ut*(seg.p2.Y-seg.p0.Y) + tt*w*(seg.p2.Y-seg.p1.Y)) * scale
	default:
		return 0
	}
	m := max(math.Abs(dx), math.Abs(dy))
	if m == 0 {
		return 0
	}
	if m > 1e-150 && m < 1e150 {
		return math.Sqrt(dx*dx + dy*dy)
	}
	return math.Hypot(dx, dy)
}

// trimSegGL5 用5点Gauss-Legendre数值求积计算原生曲线段在[a,b]上的弧长
// 入参: seg 原生几何段指针, a 起始参数, b 终止参数
// 返回: float64 近似弧长
func trimSegGL5(seg *trimSeg, a, b float64) float64 {
	half := 0.5 * (b - a)
	mid := 0.5 * (a + b)
	sum := 0.0
	for i := range 5 {
		sum += gaussLegendre5Weights[i] * trimSegSpeed(seg, mid+half*gaussLegendre5Nodes[i])
	}
	return half * sum
}

// trimSegAdaptiveArcLen 用自适应5点Gauss-Legendre细分求解高曲率或尖点曲线段的精确弧长
// 入参: seg 原生几何段指针, a 起始参数, b 终止参数, whole 整段估值, tol 误差容限, depth 当前递归深度
// 返回: float64 精确弧长
func trimSegAdaptiveArcLen(seg *trimSeg, a, b, whole, tol float64, depth int) float64 {
	mid := 0.5 * (a + b)
	left := trimSegGL5(seg, a, mid)
	right := trimSegGL5(seg, mid, b)
	combined := left + right
	if mid == a || mid == b || depth >= 48 || math.Abs(combined-whole) <= tol {
		return combined
	}
	return trimSegAdaptiveArcLen(seg, a, mid, left, tol*0.5, depth+1) + trimSegAdaptiveArcLen(seg, mid, b, right, tol*0.5, depth+1)
}

// trimSegArcLen 计算原生路径段在参数区间[a,b]上的精确弧长
// 入参: seg 原生几何段指针, a 起始参数, b 终止参数
// 返回: float64 精确弧长
func trimSegArcLen(seg *trimSeg, a, b float64) float64 {
	if b <= a {
		return 0
	}
	if seg.verb == VerbLine {
		return math.Hypot(seg.p1.X-seg.p0.X, seg.p1.Y-seg.p0.Y) * (b - a)
	}
	whole := trimSegGL5(seg, a, b)
	tol := max(1e-12, whole*1e-12)
	return trimSegAdaptiveArcLen(seg, a, b, whole, tol, 0)
}

// trimSegParamAtLen 结合区间二分与牛顿迭代反解弧长target对应的精确曲线参数t
// 入参: seg 原生几何段指针, target 目标弧长
// 返回: float64 曲线参数[0,1]
func trimSegParamAtLen(seg *trimSeg, target float64) float64 {
	if target <= 0 || seg.length <= 0 {
		return 0
	}
	if target >= seg.length {
		return 1
	}
	if seg.verb == VerbLine {
		return target / seg.length
	}
	lo, hi := 0.0, 1.0
	loLen := 0.0
	tol := max(1e-12, seg.length*1e-12)
	t := target / seg.length
	prevErr := math.Inf(1)
	for range 64 {
		cur := loLen + trimSegArcLen(seg, lo, t)
		err := cur - target
		absErr := math.Abs(err)
		if absErr <= tol || hi-lo <= 1e-12 {
			return t
		}
		if err < 0 {
			lo = t
			loLen = cur
		} else {
			hi = t
		}
		next := 0.5 * (lo + hi)
		if absErr < 0.5*prevErr {
			if speed := trimSegSpeed(seg, t); speed > 1e-12 {
				if cand := t - err/speed; cand > lo && cand < hi {
					next = cand
				}
			}
		}
		prevErr = absErr
		t = next
	}
	return 0.5 * (lo + hi)
}

// trimSegSub 使用de Casteljau细分算法（含齐次有理二次曲线）精确切分原生路径段在[t0,t1]上的子段
// 入参: seg 原生几何段指针, t0 起始参数, t1 终止参数
// 返回: trimSeg 精确切分后的原生子段
func trimSegSub(seg *trimSeg, t0, t1 float64) trimSeg {
	if t0 <= 0 && t1 >= 1 {
		return *seg
	}
	switch seg.verb {
	case VerbLine:
		return trimSeg{verb: VerbLine, p0: seg.p0.Lerp(seg.p1, t0), p1: seg.p0.Lerp(seg.p1, t1)}
	case VerbQuad:
		p0, p1, p2 := seg.p0, seg.p1, seg.p2
		if t1 < 1 {
			q0 := p0.Lerp(p1, t1)
			q1 := p1.Lerp(p2, t1)
			p1 = q0
			p2 = q0.Lerp(q1, t1)
		}
		if t0 > 0 {
			u := t0 / t1
			q0 := p0.Lerp(p1, u)
			q1 := p1.Lerp(p2, u)
			p0 = q0.Lerp(q1, u)
			p1 = q1
		}
		return trimSeg{verb: VerbQuad, p0: p0, p1: p1, p2: p2}
	case VerbCubic:
		p0, p1, p2, p3 := seg.p0, seg.p1, seg.p2, seg.p3
		if t1 < 1 {
			p01 := p0.Lerp(p1, t1)
			p12 := p1.Lerp(p2, t1)
			p23 := p2.Lerp(p3, t1)
			p012 := p01.Lerp(p12, t1)
			p123 := p12.Lerp(p23, t1)
			p1 = p01
			p2 = p012
			p3 = p012.Lerp(p123, t1)
		}
		if t0 > 0 {
			u := t0 / t1
			p01 := p0.Lerp(p1, u)
			p12 := p1.Lerp(p2, u)
			p23 := p2.Lerp(p3, u)
			p012 := p01.Lerp(p12, u)
			p123 := p12.Lerp(p23, u)
			p0 = p012.Lerp(p123, u)
			p1 = p123
			p2 = p23
		}
		return trimSeg{verb: VerbCubic, p0: p0, p1: p1, p2: p2, p3: p3}
	case VerbConic:
		u0, u1 := 1-t0, 1-t1
		w := seg.weight
		wa := u0*u0 + 2*u0*t0*w + t0*t0
		wb := u1*u1 + 2*u1*t1*w + t1*t1
		wc := u0*u1 + (u0*t1+t0*u1)*w + t0*t1
		if wc <= 1e-18 {
			return trimSeg{verb: VerbLine, p0: EvalConic(seg.p0, seg.p1, seg.p2, w, t0), p1: EvalConic(seg.p0, seg.p1, seg.p2, w, t1)}
		}
		a := Point{
			X: (u0*u0*seg.p0.X + 2*u0*t0*w*seg.p1.X + t0*t0*seg.p2.X) / wa,
			Y: (u0*u0*seg.p0.Y + 2*u0*t0*w*seg.p1.Y + t0*t0*seg.p2.Y) / wa,
		}
		b := Point{
			X: (u1*u1*seg.p0.X + 2*u1*t1*w*seg.p1.X + t1*t1*seg.p2.X) / wb,
			Y: (u1*u1*seg.p0.Y + 2*u1*t1*w*seg.p1.Y + t1*t1*seg.p2.Y) / wb,
		}
		c := Point{
			X: (u0*u1*seg.p0.X + (u0*t1+t0*u1)*w*seg.p1.X + t0*t1*seg.p2.X) / wc,
			Y: (u0*u1*seg.p0.Y + (u0*t1+t0*u1)*w*seg.p1.Y + t0*t1*seg.p2.Y) / wc,
		}
		return trimSeg{verb: VerbConic, p0: a, p1: c, p2: b, weight: wc / math.Sqrt(wa*wb)}
	default:
		return *seg
	}
}

// emitSubpathSeg 将单条原生路径段发射至PathBuilder（不含MoveTo）
// 入参: b 路径构造器, seg 原生几何段指针
func emitSubpathSeg(b *PathBuilder, seg *trimSeg) {
	switch seg.verb {
	case VerbLine:
		b.LineTo(seg.p1)
	case VerbQuad:
		b.QuadTo(seg.p1, seg.p2)
	case VerbCubic:
		b.CubicTo(seg.p1, seg.p2, seg.p3)
	case VerbConic:
		b.ConicTo(seg.p1, seg.p2, seg.weight)
	}
}

// emitTrimmedOpenSubpath 按起止弧长修剪单条开放子路径并保留全部剩余原生曲线段
// 入参: b 目标路径构造器, segs 开放子路径段列表, headLen 起点截断弧长, tailLen 终点截断弧长
func emitTrimmedOpenSubpath(b *PathBuilder, segs []trimSeg, headLen, tailLen float64) {
	if len(segs) == 0 {
		return
	}
	subLen := 0.0
	for i := range segs {
		l := trimSegArcLen(&segs[i], 0, 1)
		segs[i].length = l
		subLen += l
	}
	if headLen+tailLen >= subLen || subLen-headLen-tailLen <= DefaultEpsilon {
		return
	}
	startDist := headLen
	endDist := subLen - tailLen
	cum := 0.0
	emitted := false
	for i := range segs {
		seg := &segs[i]
		segEndCum := cum + seg.length
		if seg.length <= 0 || segEndCum <= startDist {
			cum = segEndCum
			continue
		}
		if cum >= endDist {
			break
		}
		localStart := max(0.0, startDist-cum)
		localEnd := min(seg.length, endDist-cum)
		if localEnd-localStart <= DefaultEpsilon {
			cum = segEndCum
			continue
		}
		t0, t1 := 0.0, 1.0
		if localStart > 0 {
			t0 = trimSegParamAtLen(seg, localStart)
		}
		if localEnd < seg.length {
			t1 = trimSegParamAtLen(seg, localEnd)
		}
		if t1 <= t0 {
			cum = segEndCum
			continue
		}
		sub := trimSegSub(seg, t0, t1)
		if !emitted {
			b.MoveTo(sub.p0)
			emitted = true
		}
		emitSubpathSeg(b, &sub)
		cum = segEndCum
	}
}

// ID 返回路径稳定资源标识，空路径返回0
// 返回: uint64 唯一标识
func (p Path) ID() uint64 {
	if p.data == nil {
		return 0
	}
	return p.data.id
}

// Empty 判断路径是否不含任何指令
// 返回: bool 是否为空
func (p Path) Empty() bool {
	return p.data == nil || len(p.data.verbs) == 0
}

// Len 返回路径指令条数
// 返回: int 指令数量
func (p Path) Len() int {
	if p.data == nil {
		return 0
	}
	return len(p.data.verbs)
}

// Bounds 返回预计算的精确曲线包围盒
// 返回: Rect 紧密包围盒
func (p Path) Bounds() Rect {
	if p.data == nil {
		return Rect{}
	}
	return p.data.bounds
}

// Segments 使用Go原生iter.Seq零分配遍历全部路径段
// 返回: iter.Seq[Segment] 路径段迭代器
func (p Path) Segments() iter.Seq[Segment] {
	return func(yield func(Segment) bool) {
		if p.data == nil {
			return
		}
		pi, wi := 0, 0
		pts := p.data.points
		ws := p.data.weights
		for _, v := range p.data.verbs {
			var seg Segment
			seg.Verb = v
			switch v {
			case VerbMove, VerbLine:
				seg.P0 = pts[pi]
				pi++
			case VerbQuad:
				seg.P0, seg.P1 = pts[pi], pts[pi+1]
				pi += 2
			case VerbCubic:
				seg.P0, seg.P1, seg.P2 = pts[pi], pts[pi+1], pts[pi+2]
				pi += 3
			case VerbConic:
				seg.P0, seg.P1 = pts[pi], pts[pi+1]
				seg.Weight = ws[wi]
				pi += 2
				wi++
			}
			if !yield(seg) {
				return
			}
		}
	}
}

// Transform 返回经仿射或透视矩阵变换后的新不可变路径，零值矩阵按单位矩阵处理
// 入参: m 变换矩阵
// 返回: Path 变换后的路径
func (p Path) Transform(m Matrix) Path {
	if p.Empty() || m.IsIdentity() || m.IsZero() {
		return p
	}
	if !m.Finite() {
		return Path{}
	}
	if !m.IsAffine() {
		b := p.Bounds()
		minW := math.Abs(m[6]*b.Min.X + m[7]*b.Min.Y + m[8])
		minW = min(minW, math.Abs(m[6]*b.Max.X+m[7]*b.Min.Y+m[8]))
		minW = min(minW, math.Abs(m[6]*b.Max.X+m[7]*b.Max.Y+m[8]))
		minW = min(minW, math.Abs(m[6]*b.Min.X+m[7]*b.Max.Y+m[8]))
		effScale := max(m.MaxScale()/max(minW, 1e-4), 1)
		if effScale-effScale != 0 {
			effScale = 1
		}
		p = p.Flatten(DefaultTolerance / effScale)
	}
	d := p.data
	pts := make([]Point, len(d.points))
	if m.IsAffine() {
		m0, m1, m2, m3, m4, m5 := m[0], m[1], m[2], m[3], m[4], m[5]
		for i, pt := range d.points {
			tp := Point{X: m0*pt.X + m1*pt.Y + m2, Y: m3*pt.X + m4*pt.Y + m5}
			if !tp.Finite() {
				return Path{}
			}
			pts[i] = tp
		}
	} else {
		for i, pt := range d.points {
			tp := m.TransformPoint(pt)
			if !tp.Finite() {
				return Path{}
			}
			pts[i] = tp
		}
	}
	verbs := make([]Verb, len(d.verbs))
	copy(verbs, d.verbs)
	var weights []float64
	if len(d.weights) > 0 {
		weights = make([]float64, len(d.weights))
		copy(weights, d.weights)
	}
	out := &pathData{id: allocResourceID(), verbs: verbs, points: pts, weights: weights}
	out.bounds = computePathBounds(out)
	return Path{data: out}
}

// Flatten 按弦高容差将路径内全部曲线离散为折线路径
// 入参: tol 弦高容差
// 返回: Path 折线路径
func (p Path) Flatten(tol float64) Path {
	if p.Empty() || !p.hasCurves() {
		return p
	}
	if tol <= 0 {
		tol = DefaultTolerance
	}
	d := p.data
	var b PathBuilder
	b.grow(len(d.verbs)*2, len(d.points)*2)
	var cur, start Point
	pi, wi := 0, 0
	for _, v := range d.verbs {
		switch v {
		case VerbMove:
			p0 := d.points[pi]
			pi++
			b.MoveTo(p0)
			cur, start = p0, p0
		case VerbLine:
			p0 := d.points[pi]
			pi++
			b.LineTo(p0)
			cur = p0
		case VerbQuad:
			p1, p2 := d.points[pi], d.points[pi+1]
			pi += 2
			FlattenQuad(cur, p1, p2, tol, b.LineTo)
			cur = p2
		case VerbCubic:
			p1, p2, p3 := d.points[pi], d.points[pi+1], d.points[pi+2]
			pi += 3
			FlattenCubic(cur, p1, p2, p3, tol, b.LineTo)
			cur = p3
		case VerbConic:
			p1, p2 := d.points[pi], d.points[pi+1]
			w := d.weights[wi]
			pi += 2
			wi++
			FlattenConic(cur, p1, p2, w, tol, b.LineTo)
			cur = p2
		case VerbClose:
			b.Close()
			cur = start
		}
	}
	return b.takePath()
}

// ToCurves 将路径中的有理二次弧转换为误差受控的三次贝塞尔段，供不支持Conic的格式消费
// 入参: tol 逼近容差
// 返回: Path 仅含直线与标准贝塞尔的路径
func (p Path) ToCurves(tol float64) Path {
	if p.Empty() || len(p.data.weights) == 0 {
		return p
	}
	if tol <= 0 {
		tol = DefaultTolerance
	}
	d := p.data
	var b PathBuilder
	b.grow(len(d.verbs)+len(d.weights)*2, len(d.points)+len(d.weights)*4)
	var cur, start Point
	pi, wi := 0, 0
	for _, v := range d.verbs {
		switch v {
		case VerbMove:
			p0 := d.points[pi]
			pi++
			b.MoveTo(p0)
			cur, start = p0, p0
		case VerbLine:
			p0 := d.points[pi]
			pi++
			b.LineTo(p0)
			cur = p0
		case VerbQuad:
			p1, p2 := d.points[pi], d.points[pi+1]
			pi += 2
			b.QuadTo(p1, p2)
			cur = p2
		case VerbCubic:
			p1, p2, p3 := d.points[pi], d.points[pi+1], d.points[pi+2]
			pi += 3
			b.CubicTo(p1, p2, p3)
			cur = p3
		case VerbConic:
			p1, p2 := d.points[pi], d.points[pi+1]
			w := d.weights[wi]
			pi += 2
			wi++
			ConicToCubics(cur, p1, p2, w, tol, b.CubicTo)
			cur = p2
		case VerbClose:
			b.Close()
			cur = start
		}
	}
	return b.takePath()
}

// TrimEnds 按精确弧长从各开放子路径起点截去headLen、从终点截去tailLen并完整保留剩余原生曲线段，闭合子路径原样保留
// 入参: headLen 起点截断弧长, tailLen 终点截断弧长
// 返回: Path 修剪后的不可变路径
func (p Path) TrimEnds(headLen, tailLen float64) Path {
	if math.IsNaN(headLen) || headLen < 0 {
		headLen = 0
	}
	if math.IsNaN(tailLen) || tailLen < 0 {
		tailLen = 0
	}
	if p.Empty() || (headLen <= 0 && tailLen <= 0) {
		return p
	}
	d := p.data
	var b PathBuilder
	b.grow(len(d.verbs), len(d.points))
	var segBuf [8]trimSeg
	segs := segBuf[:0]
	var start, cur Point
	hasSub := false
	flush := func(closed bool) {
		if !hasSub {
			return
		}
		if closed {
			b.MoveTo(start)
			for i := range segs {
				emitSubpathSeg(&b, &segs[i])
			}
			b.Close()
		} else {
			emitTrimmedOpenSubpath(&b, segs, headLen, tailLen)
		}
		segs = segs[:0]
		hasSub = false
	}
	pi, wi := 0, 0
	for _, v := range d.verbs {
		switch v {
		case VerbMove:
			flush(false)
			pt := d.points[pi]
			pi++
			start, cur, hasSub = pt, pt, true
		case VerbLine:
			if !hasSub {
				cur, hasSub = start, true
			}
			end := d.points[pi]
			pi++
			segs = append(segs, trimSeg{verb: VerbLine, p0: cur, p1: end})
			cur = end
		case VerbQuad:
			if !hasSub {
				cur, hasSub = start, true
			}
			c1, end := d.points[pi], d.points[pi+1]
			pi += 2
			segs = append(segs, trimSeg{verb: VerbQuad, p0: cur, p1: c1, p2: end})
			cur = end
		case VerbCubic:
			if !hasSub {
				cur, hasSub = start, true
			}
			c1, c2, end := d.points[pi], d.points[pi+1], d.points[pi+2]
			pi += 3
			segs = append(segs, trimSeg{verb: VerbCubic, p0: cur, p1: c1, p2: c2, p3: end})
			cur = end
		case VerbConic:
			if !hasSub {
				cur, hasSub = start, true
			}
			c1, end := d.points[pi], d.points[pi+1]
			w := d.weights[wi]
			pi += 2
			wi++
			segs = append(segs, trimSeg{verb: VerbConic, p0: cur, p1: c1, p2: end, weight: w})
			cur = end
		case VerbClose:
			flush(true)
			cur = start
		}
	}
	flush(false)
	return b.takePath()
}

// Rect 判断路径是否为单个正面积轴对齐闭合矩形并返回其范围
// 返回: Rect 矩形区域, bool 是否为纯矩形
func (p Path) Rect() (Rect, bool) {
	return pathRectTransformed(p, Identity())
}

// ConvexPolygon 判断路径是否为单个非退化纯直线闭合凸多边形并返回无重复闭合点的顶点序列
// 返回: []Point 凸多边形顶点, bool 是否为非退化凸多边形
func (p Path) ConvexPolygon() ([]Point, bool) {
	if p.Empty() {
		return nil, false
	}
	moves := 0
	for _, v := range p.data.verbs {
		if v == VerbMove {
			moves++
			if moves > 1 {
				return nil, false
			}
		} else if v != VerbLine && v != VerbClose {
			return nil, false
		}
	}
	polys, ok := p.linearContours()
	if !ok || len(polys) != 1 || len(polys[0]) < 3 || !IsConvexPolygon(polys[0]) {
		return nil, false
	}
	return polys[0], true
}

// Contains 按指定填充规则判断目标点是否位于路径内部
// 入参: pt 查询点, rule 填充规则
// 返回: bool 是否在路径内部
func (p Path) Contains(pt Point, rule FillRule) bool {
	if p.Empty() {
		return false
	}
	b := p.Bounds()
	if !b.Contains(pt) {
		return false
	}
	tol := min(DefaultTolerance, max(max(b.Width(), b.Height())*1e-4, 1e-9))
	winding := 0
	var cur, start Point
	hasOpen := false
	addEdge := func(a, b Point) {
		if a.Y == b.Y {
			return
		}
		if a.Y <= pt.Y {
			if b.Y > pt.Y && (b.X-a.X)*(pt.Y-a.Y)-(pt.X-a.X)*(b.Y-a.Y) > 0 {
				winding++
			}
		} else if b.Y <= pt.Y && (b.X-a.X)*(pt.Y-a.Y)-(pt.X-a.X)*(b.Y-a.Y) < 0 {
			winding--
		}
	}
	for seg := range p.Segments() {
		switch seg.Verb {
		case VerbMove:
			if hasOpen && cur != start {
				addEdge(cur, start)
			}
			cur, start, hasOpen = seg.P0, seg.P0, true
		case VerbLine:
			addEdge(cur, seg.P0)
			cur, hasOpen = seg.P0, true
		case VerbQuad:
			prev := cur
			FlattenQuad(cur, seg.P0, seg.P1, tol, func(next Point) {
				addEdge(prev, next)
				prev = next
			})
			cur, hasOpen = seg.P1, true
		case VerbCubic:
			prev := cur
			FlattenCubic(cur, seg.P0, seg.P1, seg.P2, tol, func(next Point) {
				addEdge(prev, next)
				prev = next
			})
			cur, hasOpen = seg.P2, true
		case VerbConic:
			prev := cur
			FlattenConic(cur, seg.P0, seg.P1, seg.Weight, tol, func(next Point) {
				addEdge(prev, next)
				prev = next
			})
			cur, hasOpen = seg.P1, true
		case VerbClose:
			if hasOpen && cur != start {
				addEdge(cur, start)
			}
			cur, hasOpen = start, false
		}
	}
	if hasOpen && cur != start {
		addEdge(cur, start)
	}
	if rule == FillEvenOdd {
		return (winding & 1) != 0
	}
	return winding != 0
}

// ToSVG 将路径编码为紧凑SVG d属性字符串，Conic自动转为高精度三次曲线
// 入参: precision 小数精度位数（<=0使用3）
// 返回: string SVG路径字符串
func (p Path) ToSVG(precision int) string {
	if p.Empty() {
		return ""
	}
	if precision <= 0 {
		precision = 3
	}
	curves := p.ToCurves(math.Pow(10, -float64(min(precision, 15))) * 0.5)
	d := curves.data
	var sb strings.Builder
	sb.Grow(len(d.verbs) * 14)
	var numBuf [64]byte
	zeroEps := 1e-12
	if precision > 12 {
		zeroEps = 0
	}
	writeNum := func(v float64) {
		if v-v != 0 || (zeroEps > 0 && math.Abs(v) < zeroEps) || v == 0 {
			sb.WriteByte('0')
			return
		}
		buf := strconv.AppendFloat(numBuf[:0], v, 'f', precision, 64)
		dot := -1
		for i, c := range buf {
			if c == '.' {
				dot = i
				break
			}
		}
		if dot >= 0 {
			end := len(buf)
			for end > dot && buf[end-1] == '0' {
				end--
			}
			if end == dot+1 {
				end = dot
			}
			buf = buf[:end]
		}
		if len(buf) == 2 && buf[0] == '-' && buf[1] == '0' {
			sb.WriteByte('0')
			return
		}
		sb.Write(buf)
	}
	writePt := func(pt Point) {
		writeNum(pt.X)
		sb.WriteByte(' ')
		writeNum(pt.Y)
	}
	pi := 0
	for _, v := range d.verbs {
		if sb.Len() > 0 {
			sb.WriteByte(' ')
		}
		switch v {
		case VerbMove:
			sb.WriteByte('M')
			writePt(d.points[pi])
			pi++
		case VerbLine:
			sb.WriteByte('L')
			writePt(d.points[pi])
			pi++
		case VerbQuad:
			sb.WriteByte('Q')
			writePt(d.points[pi])
			sb.WriteByte(' ')
			writePt(d.points[pi+1])
			pi += 2
		case VerbCubic:
			sb.WriteByte('C')
			writePt(d.points[pi])
			sb.WriteByte(' ')
			writePt(d.points[pi+1])
			sb.WriteByte(' ')
			writePt(d.points[pi+2])
			pi += 3
		case VerbClose:
			sb.WriteByte('Z')
		}
	}
	return sb.String()
}

// hasCurves 返回路径是否包含二次、三次或有理二次曲线段
// 返回: bool 是否含曲线段
func (p Path) hasCurves() bool {
	return p.data != nil && p.data.hasCurves
}

// linearContours 提取纯直线闭合子路径顶点序列，含曲线或开放非闭合子路径时返回false
// 返回: [][]Point 闭合多边形顶点列表, bool 是否全部为合法直线闭合轮廓
func (p Path) linearContours() ([][]Point, bool) {
	if p.Empty() {
		return nil, true
	}
	var polys [][]Point
	var cur []Point
	var start Point
	hasContour := false
	closed := true
	flush := func() bool {
		if !hasContour {
			return true
		}
		if !closed {
			if len(cur) > 1 && cur[len(cur)-1] == start {
				closed = true
			} else if len(cur) <= 1 {
				return true
			} else {
				return false
			}
		}
		if len(cur) > 1 && cur[len(cur)-1] == cur[0] {
			cur = cur[:len(cur)-1]
		}
		if len(cur) >= 3 {
			polys = append(polys, cur)
		}
		return true
	}
	for seg := range p.Segments() {
		switch seg.Verb {
		case VerbMove:
			if !flush() || !seg.P0.Finite() {
				return nil, false
			}
			start = seg.P0
			cur = []Point{seg.P0}
			hasContour = true
			closed = false
		case VerbLine:
			if !hasContour || !seg.P0.Finite() {
				return nil, false
			}
			if closed {
				if !flush() {
					return nil, false
				}
				cur = []Point{start}
				hasContour = true
				closed = false
			}
			if seg.P0 != cur[len(cur)-1] {
				cur = append(cur, seg.P0)
			}
		case VerbClose:
			if !hasContour {
				return nil, false
			}
			closed = true
		default:
			return nil, false
		}
	}
	if !flush() {
		return nil, false
	}
	return polys, true
}

// Reset 清空构造器状态并复用底层缓冲容量
func (b *PathBuilder) Reset() {
	b.verbs = b.verbs[:0]
	b.points = b.points[:0]
	b.weights = b.weights[:0]
	b.cur = Point{}
	b.start = Point{}
	b.bounds = Rect{}
	b.hasCur = false
	b.hasBounds = false
	b.hasCurves = false
}

// MoveTo 开启新的子路径
// 入参: p 起始坐标
func (b *PathBuilder) MoveTo(p Point) {
	if !p.Finite() {
		return
	}
	b.verbs = append(b.verbs, VerbMove)
	b.points = append(b.points, p)
	b.cur, b.start, b.hasCur = p, p, true
	if !b.hasCurves {
		if !b.hasBounds {
			b.bounds, b.hasBounds = Rect{Min: p, Max: p}, true
		} else {
			b.bounds = b.bounds.UnionPoint(p)
		}
	}
}

// LineTo 绘制直线到目标点
// 入参: p 终点坐标
func (b *PathBuilder) LineTo(p Point) {
	if !p.Finite() {
		return
	}
	if !b.hasCur {
		b.MoveTo(p)
		return
	}
	b.verbs = append(b.verbs, VerbLine)
	b.points = append(b.points, p)
	b.cur = p
	if !b.hasCurves {
		if !b.hasBounds {
			b.bounds, b.hasBounds = Rect{Min: p, Max: p}, true
		} else {
			b.bounds = b.bounds.UnionPoint(p)
		}
	}
}

// QuadTo 绘制二次贝塞尔曲线
// 入参: ctrl 控制点, end 终点
func (b *PathBuilder) QuadTo(ctrl, end Point) {
	if !ctrl.Finite() || !end.Finite() {
		return
	}
	if !b.hasCur {
		b.MoveTo(Point{})
	}
	b.verbs = append(b.verbs, VerbQuad)
	b.points = append(b.points, ctrl, end)
	b.cur = end
	b.hasCurves = true
}

// CubicTo 绘制三次贝塞尔曲线
// 入参: c1 控制点1, c2 控制点2, end 终点
func (b *PathBuilder) CubicTo(c1, c2, end Point) {
	if !c1.Finite() || !c2.Finite() || !end.Finite() {
		return
	}
	if !b.hasCur {
		b.MoveTo(Point{})
	}
	b.verbs = append(b.verbs, VerbCubic)
	b.points = append(b.points, c1, c2, end)
	b.cur = end
	b.hasCurves = true
}

// ConicTo 绘制有理二次弧（Conic）
// 入参: ctrl 控制点, end 终点, weight 控制点权重
func (b *PathBuilder) ConicTo(ctrl, end Point, weight float64) {
	if !ctrl.Finite() || !end.Finite() || weight <= 0 || math.IsNaN(weight) || math.IsInf(weight, 0) {
		return
	}
	if !b.hasCur {
		b.MoveTo(Point{})
	}
	if math.Abs(weight-1) <= 1e-9 {
		b.QuadTo(ctrl, end)
		return
	}
	b.verbs = append(b.verbs, VerbConic)
	b.points = append(b.points, ctrl, end)
	b.weights = append(b.weights, weight)
	b.cur = end
	b.hasCurves = true
}

// ArcTo 按端点参数添加精确椭圆弧段
// 入参: rx X半径, ry Y半径, xAxisRotDeg 旋转角度（度）, largeArc 大弧标志, sweep 顺时针标志, end 终点
func (b *PathBuilder) ArcTo(rx, ry, xAxisRotDeg float64, largeArc, sweep bool, end Point) {
	if !end.Finite() {
		return
	}
	if !b.hasCur {
		b.MoveTo(end)
		return
	}
	if !ArcToConics(b.cur, rx, ry, xAxisRotDeg, largeArc, sweep, end, b.ConicTo) {
		if b.cur.Dist(end) > DefaultEpsilon {
			b.LineTo(end)
		}
	}
}

// Close 闭合当前子路径
func (b *PathBuilder) Close() {
	if !b.hasCur {
		return
	}
	b.verbs = append(b.verbs, VerbClose)
	b.cur = b.start
}

// AddRect 追加轴对齐闭合矩形子路径
// 入参: r 矩形区域
func (b *PathBuilder) AddRect(r Rect) {
	if r.Empty() {
		return
	}
	b.verbs = append(b.verbs, VerbMove, VerbLine, VerbLine, VerbLine, VerbClose)
	b.points = append(b.points, r.Min, Point{X: r.Max.X, Y: r.Min.Y}, r.Max, Point{X: r.Min.X, Y: r.Max.Y})
	b.cur, b.start, b.hasCur = r.Min, r.Min, true
	if !b.hasCurves {
		if !b.hasBounds {
			b.bounds, b.hasBounds = r, true
		} else {
			b.bounds = b.bounds.UnionPoint(r.Min).UnionPoint(r.Max)
		}
	}
}

// AddRoundRect 追加带圆角半径的闭合矩形子路径
// 入参: r 矩形区域, rx 水平圆角半径, ry 垂直圆角半径
func (b *PathBuilder) AddRoundRect(r Rect, rx, ry float64) {
	if r.Empty() {
		return
	}
	if !(rx > DefaultEpsilon && rx-rx == 0) || !(ry > DefaultEpsilon && ry-ry == 0) {
		b.AddRect(r)
		return
	}
	rx = min(rx, r.Width()*0.5)
	ry = min(ry, r.Height()*0.5)
	w := math.Sqrt2 * 0.5
	b.MoveTo(Point{X: r.Min.X + rx, Y: r.Min.Y})
	b.LineTo(Point{X: r.Max.X - rx, Y: r.Min.Y})
	b.ConicTo(Point{X: r.Max.X, Y: r.Min.Y}, Point{X: r.Max.X, Y: r.Min.Y + ry}, w)
	b.LineTo(Point{X: r.Max.X, Y: r.Max.Y - ry})
	b.ConicTo(Point{X: r.Max.X, Y: r.Max.Y}, Point{X: r.Max.X - rx, Y: r.Max.Y}, w)
	b.LineTo(Point{X: r.Min.X + rx, Y: r.Max.Y})
	b.ConicTo(Point{X: r.Min.X, Y: r.Max.Y}, Point{X: r.Min.X, Y: r.Max.Y - ry}, w)
	b.LineTo(Point{X: r.Min.X, Y: r.Min.Y + ry})
	b.ConicTo(Point{X: r.Min.X, Y: r.Min.Y}, Point{X: r.Min.X + rx, Y: r.Min.Y}, w)
	b.Close()
}

// AddCircle 追加由四段精确有理二次弧构成的闭合正圆
// 入参: center 圆心, radius 半径
func (b *PathBuilder) AddCircle(center Point, radius float64) {
	b.AddEllipse(center, radius, radius)
}

// AddEllipse 追加由四段精确有理二次弧构成的闭合椭圆
// 入参: center 中心, rx X半径, ry Y半径
func (b *PathBuilder) AddEllipse(center Point, rx, ry float64) {
	if !center.Finite() || !(rx > DefaultEpsilon && rx-rx == 0) || !(ry > DefaultEpsilon && ry-ry == 0) {
		return
	}
	w := math.Sqrt2 * 0.5
	b.MoveTo(Point{X: center.X + rx, Y: center.Y})
	b.ConicTo(Point{X: center.X + rx, Y: center.Y + ry}, Point{X: center.X, Y: center.Y + ry}, w)
	b.ConicTo(Point{X: center.X - rx, Y: center.Y + ry}, Point{X: center.X - rx, Y: center.Y}, w)
	b.ConicTo(Point{X: center.X - rx, Y: center.Y - ry}, Point{X: center.X, Y: center.Y - ry}, w)
	b.ConicTo(Point{X: center.X + rx, Y: center.Y - ry}, Point{X: center.X + rx, Y: center.Y}, w)
	b.Close()
}

// AddPath 追加已有路径的全部指令（可选附带矩阵变换）
// 入参: p 待追加路径, m 变换矩阵（零值或单位矩阵无变换）
func (b *PathBuilder) AddPath(p Path, m Matrix) {
	if p.Empty() {
		return
	}
	if !m.IsZero() && !m.IsIdentity() {
		p = p.Transform(m)
	}
	d := p.data
	b.grow(len(b.verbs)+len(d.verbs), len(b.points)+len(d.points))
	pi, wi := 0, 0
	for _, v := range d.verbs {
		switch v {
		case VerbMove:
			b.MoveTo(d.points[pi])
			pi++
		case VerbLine:
			b.LineTo(d.points[pi])
			pi++
		case VerbQuad:
			b.QuadTo(d.points[pi], d.points[pi+1])
			pi += 2
		case VerbCubic:
			b.CubicTo(d.points[pi], d.points[pi+1], d.points[pi+2])
			pi += 3
		case VerbConic:
			b.ConicTo(d.points[pi], d.points[pi+1], d.weights[wi])
			pi += 2
			wi++
		case VerbClose:
			b.Close()
		}
	}
}

// Build 冻结当前构造结果并返回不可变Path，6点以内无权重小路径合并为单对象堆分配且不修改构造器缓冲
// 返回: Path 不可变路径
func (b *PathBuilder) Build() Path {
	nv := len(b.verbs)
	if nv == 0 {
		return Path{}
	}
	np := len(b.points)
	if nv <= 8 && np <= 6 && len(b.weights) == 0 {
		sp := new(smallPathData)
		copy(sp.verbs[:], b.verbs)
		copy(sp.points[:], b.points)
		d := &sp.data
		d.id = allocResourceID()
		d.verbs = sp.verbs[:nv:nv]
		d.points = sp.points[:np:np]
		if !b.hasCurves {
			d.bounds = b.bounds
		} else {
			d.bounds = computePathBounds(d)
		}
		return Path{data: d}
	}
	verbs := make([]Verb, nv)
	copy(verbs, b.verbs)
	points := make([]Point, np)
	copy(points, b.points)
	var weights []float64
	if len(b.weights) > 0 {
		weights = make([]float64, len(b.weights))
		copy(weights, b.weights)
	}
	d := &pathData{
		id:      allocResourceID(),
		verbs:   verbs,
		points:  points,
		weights: weights,
	}
	if !b.hasCurves {
		d.bounds = b.bounds
	} else {
		d.bounds = computePathBounds(d)
	}
	return Path{data: d}
}

// BuildAndReset 冻结当前构造结果返回不可变Path并重置构造器以零分配复用内部缓冲
// 返回: Path 不可变路径
func (b *PathBuilder) BuildAndReset() Path {
	p := b.Build()
	b.Reset()
	return p
}

// grow 预扩容内部指令与顶点缓冲以减少批量构造路径时的切片重分配
// 入参: verbs 预计指令数, points 预计顶点数
func (b *PathBuilder) grow(verbs, points int) {
	if cap(b.verbs) < verbs {
		nv := make([]Verb, len(b.verbs), verbs)
		copy(nv, b.verbs)
		b.verbs = nv
	}
	if cap(b.points) < points {
		np := make([]Point, len(b.points), points)
		copy(np, b.points)
		b.points = np
	}
}

// takePath 直接移交构造器内部切片所有权并返回不可变Path，避免一次性构造场景的二次拷贝
// 返回: Path 不可变路径
func (b *PathBuilder) takePath() Path {
	if len(b.verbs) == 0 {
		return Path{}
	}
	d := &pathData{
		id:      allocResourceID(),
		verbs:   b.verbs,
		points:  b.points,
		weights: b.weights,
	}
	if !b.hasCurves {
		d.bounds = b.bounds
	} else {
		d.bounds = computePathBounds(d)
	}
	*b = PathBuilder{}
	return Path{data: d}
}

// skipSpace 跳过空白与逗号分隔符
func (p *svgPathParser) skipSpace() {
	for p.pos < len(p.s) {
		c := p.s[p.pos]
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ',' {
			p.pos++
			continue
		}
		break
	}
}

// readFlag 读取SVG弧命令的单字符0/1标志位
// 返回: bool 标志值, error 语法错误
func (p *svgPathParser) readFlag() (bool, error) {
	p.skipSpace()
	if p.pos >= len(p.s) {
		return false, ErrInvalid
	}
	c := p.s[p.pos]
	if c != '0' && c != '1' {
		return false, ErrInvalid
	}
	p.pos++
	return c == '1', nil
}

// readPair 读取一对SVG浮点坐标
// 返回: float64 x, float64 y, error 语法错误
func (p *svgPathParser) readPair() (float64, float64, error) {
	x, err := p.readFloat()
	if err != nil {
		return 0, 0, err
	}
	y, err := p.readFloat()
	if err != nil {
		return 0, 0, err
	}
	return x, y, nil
}

// readFloat 按SVG数字词法读取紧邻拼接的浮点数
// 返回: float64 数值, error 语法错误
func (p *svgPathParser) readFloat() (float64, error) {
	p.skipSpace()
	start := p.pos
	neg := false
	if p.pos < len(p.s) {
		if p.s[p.pos] == '-' {
			neg = true
			p.pos++
		} else if p.s[p.pos] == '+' {
			p.pos++
		}
	}
	var mant uint64
	sigDigits := 0
	fracDigits := 0
	digits := false
	for p.pos < len(p.s) && p.s[p.pos] >= '0' && p.s[p.pos] <= '9' {
		d := uint64(p.s[p.pos] - '0')
		if sigDigits < 16 {
			mant = mant*10 + d
			if mant != 0 {
				sigDigits++
			}
		} else {
			sigDigits++
		}
		p.pos++
		digits = true
	}
	if p.pos < len(p.s) && p.s[p.pos] == '.' {
		p.pos++
		for p.pos < len(p.s) && p.s[p.pos] >= '0' && p.s[p.pos] <= '9' {
			d := uint64(p.s[p.pos] - '0')
			if sigDigits < 16 {
				mant = mant*10 + d
				if mant != 0 {
					sigDigits++
				}
			} else {
				sigDigits++
			}
			fracDigits++
			p.pos++
			digits = true
		}
	}
	if !digits {
		return 0, ErrInvalid
	}
	hasExp := false
	if p.pos < len(p.s) && (p.s[p.pos] == 'e' || p.s[p.pos] == 'E') {
		expPos := p.pos
		p.pos++
		if p.pos < len(p.s) && (p.s[p.pos] == '+' || p.s[p.pos] == '-') {
			p.pos++
		}
		expDigits := false
		for p.pos < len(p.s) && p.s[p.pos] >= '0' && p.s[p.pos] <= '9' {
			p.pos++
			expDigits = true
		}
		if !expDigits {
			p.pos = expPos
		} else {
			hasExp = true
		}
	}
	if !hasExp && sigDigits <= 15 && fracDigits <= 9 {
		v := float64(mant)
		if fracDigits > 0 {
			div := [10]float64{1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9}
			v /= div[fracDigits]
		}
		if neg {
			v = -v
		}
		return v, nil
	}
	v, err := strconv.ParseFloat(p.s[start:p.pos], 64)
	if err != nil || v-v != 0 {
		return 0, ErrInvalid
	}
	return v, nil
}
