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
	"cmp"
	"math"
	"slices"
	"sync"
)

// 路径布尔运算枚举与平面布尔复用缓冲上限常量
const (
	BoolUnion BoolOp = iota
	BoolIntersect
	BoolSubtract
	BoolXor
	planarBoolMaxSegCap   = 16384
	planarBoolMaxEventCap = 32768
	planarBoolMaxBandCap  = 4096
)

// planarBoolScratchPool 池化平面布尔运算临时边、交点事件、绕数索引与轮廓缝合工作切片
var planarBoolScratchPool = sync.Pool{
	New: func() any {
		return &planarBoolScratch{}
	},
}

// BoolOp 定义二维闭合区域布尔集合运算类型
type BoolOp uint8

// polySeg 表示平面划分前的原始有向边段
type polySeg struct {
	a, b      Point
	minX      float64
	maxX      float64
	minY      float64
	maxY      float64
	fromRight bool
}

// weldCell 表示顶点焊接空间哈希表中的网格单元及其唯一点链表头索引
type weldCell struct {
	gx, gy int64
	head   int32
}

// atomicEdge 保存平面划分后互不相交的规范化无向原子边及其左右路径净方向计数
type atomicEdge struct {
	a, b     Point
	u, v     int32
	leftNet  int32
	rightNet int32
}

// directedEdge 保存分类后保留的边界有向边
type directedEdge struct {
	u, v  int32
	a, b  Point
	angle float64
	used  bool
}

// splitEvent 表示单条边上的交点切分参数与共享交点坐标，用于扁平事件表替代每边独立切片
type splitEvent struct {
	segIdx int32
	t      float64
	pt     Point
}

// windSeg 保存规范化向上非水平边的紧凑几何与权重信息，供Y-Band CSR精确左射线绕数查询使用
type windSeg struct {
	ax, ay float64
	bx, by float64
	minX   float64
	u, v   int32
	w      int32
}

// windingIndex 保存按Y轴分带的紧凑CSR边索引，支持精确零偏移点绕数判定
type windingIndex struct {
	minY    float64
	maxY    float64
	invBand float64
	bands   int
	offsets []int32
	segs    []windSeg
}

// contourSegs 保存单个闭合子路径的顶点、有向边、包围盒与操作数归属
type contourSegs struct {
	pts       []Point
	segs      []polySeg
	bounds    Rect
	fromRight bool
}

// planarBoolScratch 复用runPlanarBool所需的全部中间工作切片以消除复杂布尔运算堆分配
type planarBoolScratch struct {
	all           []polySeg
	events        []splitEvent
	sortedEvents  []splitEvent
	evCounts      []int32
	evOffsets     []int32
	evCursor      []int32
	segB0         []int32
	segB1         []int32
	counts        []int32
	offsets       []int32
	cursor        []int32
	flat          []int32
	longSegs      []int32
	active        []int32
	prefMaxX      []float64
	rawEdges      []atomicEdge
	leftOffsets   []int32
	rightOffsets  []int32
	leftWindSegs  []windSeg
	rightWindSegs []windSeg
	windCounts    []int32
	windCursor    []int32
	kept          []directedEdge
	sortedKept    []directedEdge
	weldSlots     []int32
	weldCells     []weldCell
	weldUniq      []Point
	weldNext      []int32
	weldParent    []int32
	weldNodeID    []int32
	weldPoints    []Point
	edgeKeys      []uint64
	edgeSlots     []int32
	nodeOff       []int32
	nodeCursor    []int32
	loop          []Point
	cleaned       []Point
}

// Simplify 按指定填充规则归整自交或重叠路径为无自交标准定向闭合轮廓
// 入参: path 源路径, rule 填充规则, tol 离散容差
// 返回: Path 归整结果, error 错误信息
func Simplify(path Path, rule FillRule, tol float64) (Path, error) {
	if path.Empty() {
		return Path{}, nil
	}
	if tol <= 0 {
		tol = DefaultTolerance
	}
	if pts, ok := path.ConvexPolygon(); ok {
		return normalizeConvexLoop(pts), nil
	}
	contours := extractClosedContours(path, tol, false)
	if len(contours) == 0 {
		return Path{}, nil
	}
	return simplifyContours(contours, rule), nil
}

// Combine 对两条闭合路径执行零panic确定性布尔运算（并/交/差/异或）
// 入参: left 左路径, right 右路径, op 布尔运算类型, tol 离散容差
// 返回: Path 运算结果路径, error 错误信息
func Combine(left, right Path, op BoolOp, tol float64) (Path, error) {
	if tol <= 0 {
		tol = DefaultTolerance
	}
	if left.Empty() && right.Empty() {
		return Path{}, nil
	}
	if left.Empty() {
		if op == BoolUnion || op == BoolXor {
			return Simplify(right, FillNonZero, tol)
		}
		return Path{}, nil
	}
	if right.Empty() {
		if op == BoolUnion || op == BoolSubtract || op == BoolXor {
			return Simplify(left, FillNonZero, tol)
		}
		return Path{}, nil
	}
	if op == BoolUnion {
		if lr, lok := left.Rect(); lok {
			if rr, rok := right.Rect(); rok {
				union := lr.Union(rr)
				inter := lr.Intersect(rr)
				overlap := inter.Width() * inter.Height()
				uArea := union.Width() * union.Height()
				if uArea > 0 && math.Abs(lr.Width()*lr.Height()+rr.Width()*rr.Height()-overlap-uArea) <= uArea*1e-9 {
					return rectPath(union), nil
				}
			}
		}
	}
	lb, rb := left.Bounds(), right.Bounds()
	if !lb.Overlaps(rb) {
		switch op {
		case BoolIntersect:
			return Path{}, nil
		case BoolSubtract:
			return Simplify(left, FillNonZero, tol)
		case BoolUnion, BoolXor:
			ub := lb.Union(rb)
			scale := max(max(math.Abs(ub.Min.X), math.Abs(ub.Max.X)), max(math.Abs(ub.Min.Y), math.Abs(ub.Max.Y)))
			touchEps := max(scale*1e-9, max(ub.Width(), ub.Height())*1e-8)
			if lb.Empty() || rb.Empty() || lb.Max.X+touchEps < rb.Min.X || rb.Max.X+touchEps < lb.Min.X || lb.Max.Y+touchEps < rb.Min.Y || rb.Max.Y+touchEps < lb.Min.Y {
				ls, _ := Simplify(left, FillNonZero, tol)
				rs, _ := Simplify(right, FillNonZero, tol)
				var b PathBuilder
				b.AddPath(ls, Identity())
				b.AddPath(rs, Identity())
				return b.takePath(), nil
			}
		}
	}
	if op == BoolIntersect {
		if lr, lok := left.Rect(); lok {
			if rr, rok := right.Rect(); rok {
				inter := lr.Intersect(rr)
				if inter.Empty() {
					return Path{}, nil
				}
				return rectPath(inter), nil
			}
			if !rb.Empty() && rb.Min.X >= lr.Min.X && rb.Min.Y >= lr.Min.Y && rb.Max.X <= lr.Max.X && rb.Max.Y <= lr.Max.Y {
				if rp, rok := right.ConvexPolygon(); rok {
					return normalizeConvexLoop(rp), nil
				}
				return Simplify(right, FillNonZero, tol)
			}
		} else if rr, rok := right.Rect(); rok {
			if !lb.Empty() && lb.Min.X >= rr.Min.X && lb.Min.Y >= rr.Min.Y && lb.Max.X <= rr.Max.X && lb.Max.Y <= rr.Max.Y {
				if lp, lok := left.ConvexPolygon(); lok {
					return normalizeConvexLoop(lp), nil
				}
				return Simplify(left, FillNonZero, tol)
			}
		}
		lp, lok := left.ConvexPolygon()
		rp, rok := right.ConvexPolygon()
		if lok && rok {
			if ConvexContains(lp, rp) {
				return normalizeConvexLoop(rp), nil
			}
			if ConvexContains(rp, lp) {
				return normalizeConvexLoop(lp), nil
			}
			if pts, ok := ClipConvexPolygon(lp, rp); ok {
				if len(pts) < 3 || polyDegenerateArea(pts, signedPolyArea(pts)) {
					return Path{}, nil
				}
				return normalizeConvexLoop(pts), nil
			}
		}
		if rok {
			if clipped, ok := clipLinearPathByConvex(left, rp, tol); ok {
				return clipped, nil
			}
		}
		if lok {
			if clipped, ok := clipLinearPathByConvex(right, lp, tol); ok {
				return clipped, nil
			}
		}
	} else if op == BoolSubtract {
		if rr, rok := right.Rect(); rok {
			if !lb.Empty() && lb.Min.X >= rr.Min.X && lb.Min.Y >= rr.Min.Y && lb.Max.X <= rr.Max.X && lb.Max.Y <= rr.Max.Y {
				return Path{}, nil
			}
		}
	}
	leftContours := extractClosedContours(left, tol, false)
	rightContours := extractClosedContours(right, tol, true)
	if len(leftContours) == 0 && len(rightContours) == 0 {
		return Path{}, nil
	}
	pred := boolOpPredicate(op)
	if len(leftContours)+len(rightContours) > 1 {
		all := make([]contourSegs, 0, len(leftContours)+len(rightContours))
		all = append(all, leftContours...)
		all = append(all, rightContours...)
		groups := contourConnectedComponents(all)
		if len(groups) > 1 {
			var b PathBuilder
			for _, group := range groups {
				var subL, subR []contourSegs
				for _, idx := range group {
					if all[idx].fromRight {
						subR = append(subR, all[idx])
					} else {
						subL = append(subL, all[idx])
					}
				}
				var part Path
				switch {
				case len(subL) == 0:
					if op == BoolUnion || op == BoolXor {
						part = simplifyComponent(subR, FillNonZero)
					}
				case len(subR) == 0:
					if op != BoolIntersect {
						part = simplifyComponent(subL, FillNonZero)
					}
				default:
					part = runPlanarBool(flattenContourSegs(subL), flattenContourSegs(subR), pred)
				}
				if !part.Empty() {
					b.AddPath(part, Identity())
				}
			}
			return b.takePath(), nil
		}
	}
	return runPlanarBool(flattenContourSegs(leftContours), flattenContourSegs(rightContours), pred), nil
}

// IsConvexPolygon 检查无重复闭合点的顶点序列是否为非退化单圈凸多边形
// 入参: points 顶点序列
// 返回: bool 是否为非退化凸多边形
func IsConvexPolygon(points []Point) bool {
	n := len(points)
	if n < 3 {
		return false
	}
	sign := 0.0
	hasPrev := false
	var firstDX, firstDY, prevDX, prevDY float64
	firstSignX, prevSignX, flipsX := 0, 0, 0
	firstSignY, prevSignY, flipsY := 0, 0, 0
	checkTurn := func(dx0, dy0, dx1, dy1 float64) bool {
		d := convexDistance(Point{}, Pt(dx1, dy1), dx0, dy0)
		if math.IsNaN(d) || math.IsInf(d, 0) {
			return false
		}
		if d == 0 {
			return dx0*dx1+dy0*dy1 >= 0
		}
		if sign == 0 {
			sign = math.Copysign(1, d)
			return true
		}
		return sign*d >= 0
	}
	for i := range n {
		origin, end := points[i], points[(i+1)%n]
		rawDX, rawDY := end.X-origin.X, end.Y-origin.Y
		length := math.Hypot(rawDX, rawDY)
		if math.IsNaN(length) || math.IsInf(length, 0) {
			return false
		}
		if length == 0 {
			continue
		}
		dx, dy := rawDX/length, rawDY/length
		if rawDX != 0 {
			sx := 1
			if rawDX < 0 {
				sx = -1
			}
			if firstSignX == 0 {
				firstSignX = sx
			} else if sx != prevSignX {
				flipsX++
				if flipsX > 2 {
					return false
				}
			}
			prevSignX = sx
		}
		if rawDY != 0 {
			sy := 1
			if rawDY < 0 {
				sy = -1
			}
			if firstSignY == 0 {
				firstSignY = sy
			} else if sy != prevSignY {
				flipsY++
				if flipsY > 2 {
					return false
				}
			}
			prevSignY = sy
		}
		if !hasPrev {
			firstDX, firstDY = dx, dy
			hasPrev = true
		} else if !checkTurn(prevDX, prevDY, dx, dy) {
			return false
		}
		prevDX, prevDY = dx, dy
	}
	if !hasPrev || sign == 0 || !checkTurn(prevDX, prevDY, firstDX, firstDY) {
		return false
	}
	if firstSignX != 0 && prevSignX != firstSignX {
		flipsX++
	}
	if firstSignY != 0 && prevSignY != firstSignY {
		flipsY++
	}
	return flipsX <= 2 && flipsY <= 2
}

// ClipConvexPolygon 按非退化凸窗口逐边裁剪多边形，保留原绕向且不修改输入
// 入参: subject 待裁剪多边形顶点, clip 凸裁剪窗口顶点（均不含重复闭合点）
// 返回: []Point 交集顶点（少于3个不构成区域）, bool 是否满足数值精度
func ClipConvexPolygon(subject, clip []Point) ([]Point, bool) {
	if len(subject) == 0 || len(clip) == 0 {
		return nil, true
	}
	windSign := convexWindSign(clip)
	cur := subject
	var buf1, buf2 []Point
	useFirst := true
	for i, origin := range clip {
		end := clip[(i+1)%len(clip)]
		dx, dy := end.X-origin.X, end.Y-origin.Y
		length := math.Hypot(dx, dy)
		if length == 0 {
			continue
		}
		dx, dy = dx/length, dy/length
		sign := windSign
		if sign == 0 {
			sign = 1.0
			for _, p := range clip {
				if d := convexDistance(origin, p, dx, dy); d != 0 {
					sign = math.Copysign(1, d)
					break
				}
			}
		}
		if len(cur) == 0 {
			break
		}
		var clipped []Point
		if useFirst {
			if cap(buf1) < len(cur)+2 {
				buf1 = make([]Point, 0, len(cur)+4)
			}
			clipped = buf1[:0]
		} else {
			if cap(buf2) < len(cur)+2 {
				buf2 = make([]Point, 0, len(cur)+4)
			}
			clipped = buf2[:0]
		}
		prev := cur[len(cur)-1]
		prevDist := sign * convexDistance(origin, prev, dx, dy)
		if math.IsNaN(prevDist) || math.IsInf(prevDist, 0) {
			return nil, false
		}
		for _, p := range cur {
			d := sign * convexDistance(origin, p, dx, dy)
			if math.IsNaN(d) || math.IsInf(d, 0) {
				return nil, false
			}
			if (d >= 0) != (prevDist >= 0) {
				scale := max(math.Abs(d), math.Abs(prevDist))
				fraction := (prevDist / scale) / (prevDist/scale - d/scale)
				inter := prev.Lerp(p, fraction)
				if dx == 0 {
					inter.X = origin.X
				}
				if dy == 0 {
					inter.Y = origin.Y
				}
				if len(clipped) == 0 || inter != clipped[len(clipped)-1] {
					clipped = append(clipped, inter)
				}
			}
			if d >= 0 {
				if len(clipped) == 0 || p != clipped[len(clipped)-1] {
					clipped = append(clipped, p)
				}
			}
			prev, prevDist = p, d
		}
		if len(clipped) > 1 && clipped[0] == clipped[len(clipped)-1] {
			clipped = clipped[:len(clipped)-1]
		}
		if useFirst {
			buf1 = clipped
		} else {
			buf2 = clipped
		}
		useFirst = !useFirst
		cur = clipped
	}
	return cur, true
}

// ConvexContains 判断非退化凸多边形outer是否完整包含点集inner的全部顶点
// 入参: outer 外层凸多边形顶点, inner 待测点集
// 返回: bool 是否完全包含
func ConvexContains(outer, inner []Point) bool {
	if len(outer) < 3 || len(inner) == 0 {
		return false
	}
	windSign := convexWindSign(outer)
	for i, origin := range outer {
		end := outer[(i+1)%len(outer)]
		dx, dy := end.X-origin.X, end.Y-origin.Y
		length := math.Hypot(dx, dy)
		if length == 0 {
			continue
		}
		dx, dy = dx/length, dy/length
		sign := windSign
		if sign == 0 {
			sign = 1.0
			for _, p := range outer {
				if d := convexDistance(origin, p, dx, dy); d != 0 {
					sign = math.Copysign(1, d)
					break
				}
			}
		}
		for _, pt := range inner {
			d := sign * convexDistance(origin, pt, dx, dy)
			if math.IsNaN(d) || math.IsInf(d, 0) || d < 0 {
				return false
			}
		}
	}
	return true
}

// ClipBounds 精确计算路径按非零填充规则被轴对齐矩形裁剪后的紧凑包围盒
// 单闭合非退化凸多边形全在裁剪框内时直接返回，常规单向轮廓走复用缓冲Sutherland-Hodgman直算，孔洞触边或非共线零面积自交场景自动回退完整布尔求交
// 入参: subject 待裁剪路径, clip 轴对齐裁剪矩形, tol 曲线平坦化容差
// 返回: Rect 裁剪后的紧凑外接矩形, bool 是否存在非空交集
func ClipBounds(subject Path, clip Rect, tol float64) (Rect, bool) {
	if subject.Empty() || clip.Empty() {
		return Rect{}, false
	}
	sb := subject.Bounds()
	if sb.Empty() || sb.Max.X <= clip.Min.X || sb.Min.X >= clip.Max.X || sb.Max.Y <= clip.Min.Y || sb.Min.Y >= clip.Max.Y {
		return Rect{}, false
	}
	if sb.Min.X >= clip.Min.X && sb.Min.Y >= clip.Min.Y && sb.Max.X <= clip.Max.X && sb.Max.Y <= clip.Max.Y {
		if _, ok := subject.ConvexPolygon(); ok {
			return sb, true
		}
	}
	if tol <= 0 {
		tol = DefaultTolerance
	}
	sc := acquireStrokeScratch()
	defer releaseStrokeScratch(sc)
	flattenSubpathsInto(subject, tol, &sc.subs, &sc.flatPts)
	var posBox, negBox Rect
	hasPos, hasNeg := false, false
	posArea, negArea := 0.0, 0.0
	needFallback := false
	for _, sp := range sc.subs {
		poly := sc.flatPts[sp.start : sp.start+sp.count]
		if len(poly) >= 2 && poly[len(poly)-1] == poly[0] {
			poly = poly[:len(poly)-1]
		}
		if len(poly) < 3 {
			continue
		}
		pMinX, pMaxX := poly[0].X, poly[0].X
		pMinY, pMaxY := poly[0].Y, poly[0].Y
		for _, pt := range poly[1:] {
			pMinX, pMaxX = min(pMinX, pt.X), max(pMaxX, pt.X)
			pMinY, pMaxY = min(pMinY, pt.Y), max(pMaxY, pt.Y)
		}
		if pMaxX <= clip.Min.X || pMinX >= clip.Max.X || pMaxY <= clip.Min.Y || pMinY >= clip.Max.Y {
			continue
		}
		var clipped []Point
		var box Rect
		if pMinX >= clip.Min.X && pMaxX <= clip.Max.X && pMinY >= clip.Min.Y && pMaxY <= clip.Max.Y {
			clipped = poly
			box = Rect{Min: Point{X: pMinX, Y: pMinY}, Max: Point{X: pMaxX, Y: pMaxY}}
		} else {
			clipped = clipPolyToRect(poly, clip, &sc.left, &sc.right)
			if len(clipped) < 3 {
				continue
			}
			minX, maxX := clipped[0].X, clipped[0].X
			minY, maxY := clipped[0].Y, clipped[0].Y
			for _, pt := range clipped[1:] {
				minX, maxX = min(minX, pt.X), max(maxX, pt.X)
				minY, maxY = min(minY, pt.Y), max(maxY, pt.Y)
			}
			box = Rect{Min: Point{X: minX, Y: minY}, Max: Point{X: maxX, Y: maxY}}
		}
		area := signedPolyArea(clipped)
		if math.Abs(area) <= 1e-12 {
			if hasNonCollinearPoints(clipped) {
				needFallback = true
				break
			}
			continue
		}
		if area > 0 {
			if !hasPos {
				posBox = box
				hasPos = true
			} else {
				posBox = posBox.Union(box)
			}
			posArea += area
		} else {
			if !hasNeg {
				negBox = box
				hasNeg = true
			} else {
				negBox = negBox.Union(box)
			}
			negArea += area
		}
	}
	if !needFallback {
		if !hasPos && !hasNeg {
			return Rect{}, false
		}
		if hasPos && !hasNeg {
			return posBox, !posBox.Empty()
		}
		if hasNeg && !hasPos {
			return negBox, !negBox.Empty()
		}
		if math.Abs(posArea+negArea) > 1e-12 {
			outer, inner := posBox, negBox
			if -negArea > posArea {
				outer, inner = negBox, posBox
			}
			if inner.Min.X > outer.Min.X+1e-9 && inner.Min.Y > outer.Min.Y+1e-9 && inner.Max.X < outer.Max.X-1e-9 && inner.Max.Y < outer.Max.Y-1e-9 {
				return outer, !outer.Empty()
			}
		}
	}
	var rb PathBuilder
	rb.AddRect(clip)
	res, err := Combine(subject, rb.takePath(), BoolIntersect, tol)
	if err != nil || res.Empty() {
		return Rect{}, false
	}
	out := res.Bounds()
	return out, !out.Empty()
}

// boolOpPredicate 返回指定布尔运算对应的左右环绕数归属判定函数
// 入参: op 布尔运算类型
// 返回: func(int, int) bool 区域归属判定函数
func boolOpPredicate(op BoolOp) func(wL, wR int) bool {
	return func(wL, wR int) bool {
		inL, inR := wL != 0, wR != 0
		switch op {
		case BoolUnion:
			return inL || inR
		case BoolIntersect:
			return inL && inR
		case BoolSubtract:
			return inL && !inR
		case BoolXor:
			return inL != inR
		default:
			return false
		}
	}
}

// extractClosedContours 将路径离散为带轴对齐包围盒的闭合子路径列表
// 入参: path 源路径, tol 离散容差, fromRight 是否归属右操作数
// 返回: []contourSegs 闭合轮廓列表
func extractClosedContours(path Path, tol float64, fromRight bool) []contourSegs {
	sc := acquireStrokeScratch()
	defer releaseStrokeScratch(sc)
	flattenSubpathsInto(path, tol, &sc.subs, &sc.flatPts)
	totalPts := 0
	for _, sp := range sc.subs {
		if sp.count >= 3 {
			totalPts += sp.count
		}
	}
	if totalPts == 0 {
		return nil
	}
	allPts := make([]Point, 0, totalPts)
	allSegs := make([]polySeg, 0, totalPts)
	out := make([]contourSegs, 0, len(sc.subs))
	for _, sp := range sc.subs {
		pts := compactPolylineInto(sc.flatPts[sp.start:sp.start+sp.count], true, sc.compact[:0])
		sc.compact = pts
		if len(pts) < 3 {
			continue
		}
		segStart := len(allSegs)
		minX, minY := math.Inf(1), math.Inf(1)
		maxX, maxY := math.Inf(-1), math.Inf(-1)
		for i := range pts {
			a := pts[i]
			b := pts[(i+1)%len(pts)]
			sMinX, sMaxX := min(a.X, b.X), max(a.X, b.X)
			sMinY, sMaxY := min(a.Y, b.Y), max(a.Y, b.Y)
			minX, minY = min(minX, sMinX), min(minY, sMinY)
			maxX, maxY = max(maxX, sMaxX), max(maxY, sMaxY)
			allSegs = append(allSegs, polySeg{
				a:         a,
				b:         b,
				minX:      sMinX,
				maxX:      sMaxX,
				minY:      sMinY,
				maxY:      sMaxY,
				fromRight: fromRight,
			})
		}
		ptStart := len(allPts)
		allPts = append(allPts, pts...)
		out = append(out, contourSegs{
			pts:       allPts[ptStart:len(allPts):len(allPts)],
			segs:      allSegs[segStart:len(allSegs):len(allSegs)],
			bounds:    Rect{Min: Point{X: minX, Y: minY}, Max: Point{X: maxX, Y: maxY}},
			fromRight: fromRight,
		})
	}
	return out
}

// flattenContourSegs 将多个轮廓的边集展平为单个有向边切片
// 入参: contours 闭合轮廓列表
// 返回: []polySeg 合并后的有向边列表
func flattenContourSegs(contours []contourSegs) []polySeg {
	if len(contours) == 1 {
		return contours[0].segs
	}
	total := 0
	for _, c := range contours {
		total += len(c.segs)
	}
	out := make([]polySeg, 0, total)
	for _, c := range contours {
		out = append(out, c.segs...)
	}
	return out
}

// contourConnectedComponents 按包围盒扫描重叠关系将闭合轮廓划分为独立连通分量
// 入参: contours 闭合轮廓列表
// 返回: [][]int 各连通分量包含的轮廓索引集合
func contourConnectedComponents(contours []contourSegs) [][]int {
	n := len(contours)
	minX, minY := contours[0].bounds.Min.X, contours[0].bounds.Min.Y
	maxX, maxY := contours[0].bounds.Max.X, contours[0].bounds.Max.Y
	order := make([]int, n)
	parent := make([]int, n)
	for i := range n {
		order[i] = i
		parent[i] = i
		b := contours[i].bounds
		if b.Min.X < minX {
			minX = b.Min.X
		}
		if b.Max.X > maxX {
			maxX = b.Max.X
		}
		if b.Min.Y < minY {
			minY = b.Min.Y
		}
		if b.Max.Y > maxY {
			maxY = b.Max.Y
		}
	}
	scale := max(max(math.Abs(minX), math.Abs(maxX)), max(math.Abs(minY), math.Abs(maxY)))
	overlapEps := max(scale*1e-9, max(maxX-minX, maxY-minY)*1e-8)
	slices.SortFunc(order, func(a, b int) int {
		if c := cmp.Compare(contours[a].bounds.Min.X, contours[b].bounds.Min.X); c != 0 {
			return c
		}
		return cmp.Compare(contours[a].bounds.Min.Y, contours[b].bounds.Min.Y)
	})
	find := func(x int) int {
		for parent[x] != x {
			parent[x] = parent[parent[x]]
			x = parent[x]
		}
		return x
	}
	for i := range n {
		ia := order[i]
		ba := contours[ia].bounds
		maxXA := ba.Max.X + overlapEps
		minYA := ba.Min.Y - overlapEps
		maxYA := ba.Max.Y + overlapEps
		for j := i + 1; j < n; j++ {
			ib := order[j]
			bb := contours[ib].bounds
			if bb.Min.X > maxXA {
				break
			}
			if bb.Max.Y < minYA || bb.Min.Y > maxYA {
				continue
			}
			ra, rb := find(ia), find(ib)
			if ra != rb {
				parent[rb] = ra
			}
		}
	}
	rootToComp := make([]int, n)
	for i := range rootToComp {
		rootToComp[i] = -1
	}
	var groups [][]int
	for i := range n {
		r := find(i)
		ci := rootToComp[r]
		if ci < 0 {
			ci = len(groups)
			rootToComp[r] = ci
			groups = append(groups, nil)
		}
		groups[ci] = append(groups[ci], i)
	}
	return groups
}

// normalizeConvexLoop 将非退化单圈凸多边形归整为标准正向无冗余共线点闭合路径
// 入参: pts 凸多边形顶点序列
// 返回: Path 规范正向闭合路径
func normalizeConvexLoop(pts []Point) Path {
	area2 := signedPolyArea(pts)
	if polyDegenerateArea(pts, area2) {
		return Path{}
	}
	ordered := make([]Point, len(pts))
	if area2 > 0 {
		copy(ordered, pts)
	} else {
		for i := range pts {
			ordered[i] = pts[len(pts)-1-i]
		}
	}
	loop := simplifyCollinearLoop(ordered)
	if len(loop) < 3 {
		return Path{}
	}
	return polygonPath(loop)
}

// simplifyContours 按包围盒连通分量分治归整闭合轮廓集合
// 入参: contours 闭合轮廓列表, rule 填充规则
// 返回: Path 归整后的闭合轮廓路径
func simplifyContours(contours []contourSegs, rule FillRule) Path {
	if len(contours) == 1 {
		return simplifyComponent(contours, rule)
	}
	groups := contourConnectedComponents(contours)
	if len(groups) == 1 {
		return simplifyComponent(contours, rule)
	}
	var b PathBuilder
	for _, group := range groups {
		sub := make([]contourSegs, len(group))
		for i, idx := range group {
			sub[i] = contours[idx]
		}
		if part := simplifyComponent(sub, rule); !part.Empty() {
			b.AddPath(part, Identity())
		}
	}
	return b.takePath()
}

// simplifyComponent 对单个连通分量执行凸多边形快速归整或平面扫描求交归整
// 入参: contours 同一连通分量内的轮廓集合, rule 填充规则
// 返回: Path 归整轮廓路径
func simplifyComponent(contours []contourSegs, rule FillRule) Path {
	if len(contours) == 1 && IsConvexPolygon(contours[0].pts) {
		return normalizeConvexLoop(contours[0].pts)
	}
	return runPlanarBool(flattenContourSegs(contours), nil, func(wL, _ int) bool {
		if rule == FillEvenOdd {
			return (wL & 1) != 0
		}
		return wL != 0
	})
}

// acquirePlanarBoolScratch 从复用池借出平面布尔临时工作区
// 返回: *planarBoolScratch 工作区实例
func acquirePlanarBoolScratch() *planarBoolScratch {
	return planarBoolScratchPool.Get().(*planarBoolScratch)
}

// releasePlanarBoolScratch 按容量上限截断超大工作切片后归还平面布尔工作区
// 入参: sc 待归还工作区
func releasePlanarBoolScratch(sc *planarBoolScratch) {
	if cap(sc.all) > planarBoolMaxSegCap {
		sc.all = nil
	}
	if cap(sc.events) > planarBoolMaxEventCap {
		sc.events = nil
	}
	if cap(sc.sortedEvents) > planarBoolMaxEventCap {
		sc.sortedEvents = nil
	}
	if cap(sc.evCounts) > planarBoolMaxSegCap {
		sc.evCounts = nil
	}
	if cap(sc.evOffsets) > planarBoolMaxSegCap {
		sc.evOffsets = nil
	}
	if cap(sc.evCursor) > planarBoolMaxSegCap {
		sc.evCursor = nil
	}
	if cap(sc.segB0) > planarBoolMaxSegCap {
		sc.segB0 = nil
	}
	if cap(sc.segB1) > planarBoolMaxSegCap {
		sc.segB1 = nil
	}
	if cap(sc.counts) > planarBoolMaxBandCap {
		sc.counts = nil
	}
	if cap(sc.offsets) > planarBoolMaxBandCap {
		sc.offsets = nil
	}
	if cap(sc.cursor) > planarBoolMaxBandCap {
		sc.cursor = nil
	}
	if cap(sc.flat) > planarBoolMaxEventCap {
		sc.flat = nil
	}
	if cap(sc.longSegs) > planarBoolMaxSegCap {
		sc.longSegs = nil
	}
	if cap(sc.active) > planarBoolMaxSegCap {
		sc.active = nil
	}
	if cap(sc.prefMaxX) > planarBoolMaxSegCap {
		sc.prefMaxX = nil
	}
	if cap(sc.rawEdges) > planarBoolMaxEventCap {
		sc.rawEdges = nil
	}
	if cap(sc.leftOffsets) > planarBoolMaxBandCap {
		sc.leftOffsets = nil
	}
	if cap(sc.rightOffsets) > planarBoolMaxBandCap {
		sc.rightOffsets = nil
	}
	if cap(sc.leftWindSegs) > planarBoolMaxEventCap {
		sc.leftWindSegs = nil
	}
	if cap(sc.rightWindSegs) > planarBoolMaxEventCap {
		sc.rightWindSegs = nil
	}
	if cap(sc.windCounts) > planarBoolMaxBandCap {
		sc.windCounts = nil
	}
	if cap(sc.windCursor) > planarBoolMaxBandCap {
		sc.windCursor = nil
	}
	if cap(sc.kept) > planarBoolMaxEventCap {
		sc.kept = nil
	}
	if cap(sc.sortedKept) > planarBoolMaxEventCap {
		sc.sortedKept = nil
	}
	if cap(sc.weldSlots) > planarBoolMaxEventCap*4 {
		sc.weldSlots = nil
	}
	if cap(sc.weldCells) > planarBoolMaxEventCap*2 {
		sc.weldCells = nil
	}
	if cap(sc.weldUniq) > planarBoolMaxEventCap*2 {
		sc.weldUniq = nil
	}
	if cap(sc.weldNext) > planarBoolMaxEventCap*2 {
		sc.weldNext = nil
	}
	if cap(sc.weldParent) > planarBoolMaxEventCap*2 {
		sc.weldParent = nil
	}
	if cap(sc.weldNodeID) > planarBoolMaxEventCap*2 {
		sc.weldNodeID = nil
	}
	if cap(sc.weldPoints) > planarBoolMaxEventCap {
		sc.weldPoints = nil
	}
	if cap(sc.edgeKeys) > planarBoolMaxEventCap*4 {
		sc.edgeKeys = nil
	}
	if cap(sc.edgeSlots) > planarBoolMaxEventCap*4 {
		sc.edgeSlots = nil
	}
	if cap(sc.nodeOff) > planarBoolMaxEventCap {
		sc.nodeOff = nil
	}
	if cap(sc.nodeCursor) > planarBoolMaxEventCap {
		sc.nodeCursor = nil
	}
	if cap(sc.loop) > planarBoolMaxSegCap {
		sc.loop = nil
	}
	if cap(sc.cleaned) > planarBoolMaxSegCap {
		sc.cleaned = nil
	}
	planarBoolScratchPool.Put(sc)
}

// runPlanarBool 基于Y桶与X有序活动边表求交、4邻格顶点焊接去重与拓扑对齐精确绕数分类执行稳健布尔区域提取
// 入参: leftSegs 左路径边, rightSegs 右路径边, pred 区域归属判定函数（左绕数与右绕数）
// 返回: Path 结果轮廓路径
func runPlanarBool(leftSegs, rightSegs []polySeg, pred func(wL, wR int) bool) Path {
	totalSegs := len(leftSegs) + len(rightSegs)
	if totalSegs == 0 {
		return Path{}
	}
	sc := acquirePlanarBoolScratch()
	defer releasePlanarBoolScratch(sc)
	if cap(sc.all) < totalSegs {
		sc.all = make([]polySeg, 0, totalSegs)
	}
	all := append(sc.all[:0], leftSegs...)
	all = append(all, rightSegs...)
	sc.all = all
	minX, maxX := all[0].minX, all[0].maxX
	minY, maxY := all[0].minY, all[0].maxY
	for _, s := range all[1:] {
		if s.minX < minX {
			minX = s.minX
		}
		if s.maxX > maxX {
			maxX = s.maxX
		}
		if s.minY < minY {
			minY = s.minY
		}
		if s.maxY > maxY {
			maxY = s.maxY
		}
	}
	absMax := max(max(math.Abs(minX), math.Abs(maxX)), max(math.Abs(minY), math.Abs(maxY)))
	span := max(maxX-minX, maxY-minY)
	scale := max(absMax, span)
	if scale == 0 {
		return Path{}
	}
	weldEps := max(scale*1e-10, span*1e-9)
	bboxEps := weldEps * 2
	colTol := weldEps
	events := collectPlanarIntersections(all, bboxEps, colTol, sc)
	sc.events = events
	needEdges := len(all) + len(events)
	if cap(sc.rawEdges) < needEdges {
		sc.rawEdges = make([]atomicEdge, 0, needEdges)
	}
	rawEdges := sc.rawEdges[:0]
	if len(events) == 0 {
		for _, s := range all {
			var lNet, rNet int32
			if s.fromRight {
				rNet = 1
			} else {
				lNet = 1
			}
			rawEdges = append(rawEdges, atomicEdge{a: s.a, b: s.b, leftNet: lNet, rightNet: rNet})
		}
	} else {
		nSeg := len(all)
		if cap(sc.evCounts) < nSeg {
			sc.evCounts = make([]int32, nSeg)
		}
		evCounts := sc.evCounts[:nSeg]
		clear(evCounts)
		for _, ev := range events {
			evCounts[ev.segIdx]++
		}
		if cap(sc.evOffsets) < nSeg+1 {
			sc.evOffsets = make([]int32, nSeg+1)
		}
		evOffsets := sc.evOffsets[:nSeg+1]
		evOffsets[0] = 0
		for i := range nSeg {
			evOffsets[i+1] = evOffsets[i] + evCounts[i]
		}
		if cap(sc.evCursor) < nSeg {
			sc.evCursor = make([]int32, nSeg)
		}
		evCursor := sc.evCursor[:nSeg]
		copy(evCursor, evOffsets[:nSeg])
		if cap(sc.sortedEvents) < len(events) {
			sc.sortedEvents = make([]splitEvent, len(events))
		}
		sortedEvents := sc.sortedEvents[:len(events)]
		for _, ev := range events {
			pos := evCursor[ev.segIdx]
			sortedEvents[pos] = ev
			evCursor[ev.segIdx] = pos + 1
		}
		for i, s := range all {
			var lNet, rNet int32
			if s.fromRight {
				rNet = 1
			} else {
				lNet = 1
			}
			evs := sortedEvents[evOffsets[i]:evOffsets[i+1]]
			if len(evs) == 0 {
				rawEdges = append(rawEdges, atomicEdge{a: s.a, b: s.b, leftNet: lNet, rightNet: rNet})
				continue
			}
			if len(evs) > 1 {
				if len(evs) <= 32 {
					for j := 1; j < len(evs); j++ {
						cur := evs[j]
						k := j - 1
						for k >= 0 && evs[k].t > cur.t {
							evs[k+1] = evs[k]
							k--
						}
						evs[k+1] = cur
					}
				} else {
					slices.SortFunc(evs, func(a, b splitEvent) int {
						return cmp.Compare(a.t, b.t)
					})
				}
			}
			prevT := 0.0
			prevPt := s.a
			for _, ev := range evs {
				if ev.t-prevT <= 1e-10 {
					continue
				}
				rawEdges = append(rawEdges, atomicEdge{a: prevPt, b: ev.pt, leftNet: lNet, rightNet: rNet})
				prevT = ev.t
				prevPt = ev.pt
			}
			if 1.0-prevT > 1e-10 {
				rawEdges = append(rawEdges, atomicEdge{a: prevPt, b: s.b, leftNet: lNet, rightNet: rNet})
			}
		}
	}
	sc.rawEdges = rawEdges
	edges, numNodes := weldAtomicEdges(rawEdges, weldEps, sc)
	if len(edges) == 0 {
		return Path{}
	}
	leftIdx := buildWindingIndex(edges, false, &sc.leftOffsets, &sc.leftWindSegs, &sc.windCounts, &sc.windCursor)
	rightIdx := buildWindingIndex(edges, true, &sc.rightOffsets, &sc.rightWindSegs, &sc.windCounts, &sc.windCursor)
	if cap(sc.kept) < len(edges) {
		sc.kept = make([]directedEdge, 0, len(edges))
	}
	kept := sc.kept[:0]
	for _, e := range edges {
		if e.leftNet == 0 && e.rightNet == 0 {
			continue
		}
		mid := e.a.Lerp(e.b, 0.5)
		loY, hiY := e.a.Y, e.b.Y
		if loY > hiY {
			loY, hiY = hiY, loY
		}
		var wLL, wLR, wRL, wRR int
		if mid.Y > loY && mid.Y < hiY {
			wBaseL := leftIdx.windingSkip(mid, e.u, e.v)
			wBaseR := rightIdx.windingSkip(mid, e.u, e.v)
			if e.a.Y < e.b.Y {
				wLL, wRL = wBaseL, wBaseR
				wLR, wRR = wBaseL-int(e.leftNet), wBaseR-int(e.rightNet)
			} else {
				wLL, wRL = wBaseL+int(e.leftNet), wBaseR+int(e.rightNet)
				wLR, wRR = wBaseL, wBaseR
			}
		} else {
			wUpL, wDownL := leftIdx.windingHoriz(mid.X, loY, hiY, e.u, e.v)
			wUpR, wDownR := rightIdx.windingHoriz(mid.X, loY, hiY, e.u, e.v)
			if e.a.X < e.b.X {
				wLL, wRL = wUpL, wUpR
				wLR, wRR = wDownL, wDownR
			} else {
				wLL, wRL = wDownL, wDownR
				wLR, wRR = wUpL, wUpR
			}
		}
		inLeft := pred(wLL, wRL)
		inRight := pred(wLR, wRR)
		if inLeft == inRight {
			continue
		}
		if inLeft {
			kept = append(kept, directedEdge{u: e.u, v: e.v, a: e.a, b: e.b, angle: math.Atan2(e.b.Y-e.a.Y, e.b.X-e.a.X)})
		} else {
			kept = append(kept, directedEdge{u: e.v, v: e.u, a: e.b, b: e.a, angle: math.Atan2(e.a.Y-e.b.Y, e.a.X-e.b.X)})
		}
	}
	sc.kept = kept
	return stitchDirectedEdges(kept, numNodes, sc)
}

// planarNextPow2 返回不小于n的最小2的幂次容量
// 入参: n 最小槽位数
// 返回: int 2的幂次容量
func planarNextPow2(n int) int {
	p := 16
	for p < n {
		p <<= 1
	}
	return p
}

// hashWeldCell 将整数网格坐标混洗为低碰撞64位哈希值
// 入参: gx 网格横坐标, gy 网格纵坐标
// 返回: uint64 哈希值
func hashWeldCell(gx, gy int64) uint64 {
	h := uint64(gx)*0x9e3779b97f4a7c15 ^ uint64(gy)*0xbf58476d1ce4e5b9
	return h ^ (h >> 32)
}

// weldAtomicEdges 基于开放定址空间网格哈希表、4邻格并查集与无向边哈希去重将近邻端点聚类为统一顶点编号，消除固定网格半整数边界撕裂
// 入参: rawEdges 待焊接原始原子边切片, weldEps 顶点焊接半径, sc 复用工作区
// 返回: []atomicEdge 规范化去重后的有效原子边切片, int 唯一顶点总数
func weldAtomicEdges(rawEdges []atomicEdge, weldEps float64, sc *planarBoolScratch) ([]atomicEdge, int) {
	if len(rawEdges) == 0 {
		return rawEdges[:0], 0
	}
	m2 := len(rawEdges) * 2
	tableSize := planarNextPow2(m2 * 2)
	if cap(sc.weldSlots) < tableSize {
		sc.weldSlots = make([]int32, tableSize)
	}
	slots := sc.weldSlots[:tableSize]
	clear(slots)
	mask := uint64(tableSize - 1)
	cells := sc.weldCells[:0]
	uniq := sc.weldUniq[:0]
	next := sc.weldNext[:0]
	invCell := 1.0 / (weldEps * (1.0 + 1e-6))
	for i := range rawEdges {
		for side := range 2 {
			p := rawEdges[i].a
			if side == 1 {
				p = rawEdges[i].b
			}
			gx := int64(math.Floor(p.X * invCell))
			gy := int64(math.Floor(p.Y * invCell))
			slot := hashWeldCell(gx, gy) & mask
			var uid int32
			for {
				ent := slots[slot]
				if ent == 0 {
					uid = int32(len(uniq))
					uniq = append(uniq, p)
					next = append(next, -1)
					slots[slot] = int32(len(cells)) + 1
					cells = append(cells, weldCell{gx: gx, gy: gy, head: uid})
					break
				}
				c := &cells[ent-1]
				if c.gx == gx && c.gy == gy {
					found := int32(-1)
					for u := c.head; u >= 0; u = next[u] {
						if uniq[u] == p {
							found = u
							break
						}
					}
					if found >= 0 {
						uid = found
					} else {
						uid = int32(len(uniq))
						uniq = append(uniq, p)
						next = append(next, c.head)
						c.head = uid
					}
					break
				}
				slot = (slot + 1) & mask
			}
			if side == 0 {
				rawEdges[i].u = uid
			} else {
				rawEdges[i].v = uid
			}
		}
	}
	sc.weldCells = cells
	sc.weldUniq = uniq
	sc.weldNext = next
	numUniq := len(uniq)
	if cap(sc.weldParent) < numUniq {
		sc.weldParent = make([]int32, numUniq)
	}
	parent := sc.weldParent[:numUniq]
	for i := range numUniq {
		parent[i] = int32(i)
	}
	merged := false
	find := func(x int32) int32 {
		for parent[x] != x {
			parent[x] = parent[parent[x]]
			x = parent[x]
		}
		return x
	}
	union := func(a, b int32) {
		ra, rb := find(a), find(b)
		if ra == rb {
			return
		}
		merged = true
		if ra < rb {
			parent[rb] = ra
		} else {
			parent[ra] = rb
		}
	}
	weldEpsSq := weldEps * weldEps
	weldHeadPair := func(h1, h2 int32) {
		for u := h1; u >= 0; u = next[u] {
			pu := uniq[u]
			for v := h2; v >= 0; v = next[v] {
				pv := uniq[v]
				dx, dy := pv.X-pu.X, pv.Y-pu.Y
				if dx*dx+dy*dy <= weldEpsSq {
					union(u, v)
				}
			}
		}
	}
	lookupCellHead := func(gx, gy int64) int32 {
		slot := hashWeldCell(gx, gy) & mask
		for {
			ent := slots[slot]
			if ent == 0 {
				return -1
			}
			c := cells[ent-1]
			if c.gx == gx && c.gy == gy {
				return c.head
			}
			slot = (slot + 1) & mask
		}
	}
	for ci := range cells {
		c := cells[ci]
		for u := c.head; u >= 0; u = next[u] {
			pu := uniq[u]
			for v := next[u]; v >= 0; v = next[v] {
				pv := uniq[v]
				dx, dy := pv.X-pu.X, pv.Y-pu.Y
				if dx*dx+dy*dy <= weldEpsSq {
					union(u, v)
				}
			}
		}
		gx, gy := c.gx, c.gy
		if gy < math.MaxInt64 {
			if nh := lookupCellHead(gx, gy+1); nh >= 0 {
				weldHeadPair(c.head, nh)
			}
		}
		if gx < math.MaxInt64 {
			if gy > math.MinInt64 {
				if nh := lookupCellHead(gx+1, gy-1); nh >= 0 {
					weldHeadPair(c.head, nh)
				}
			}
			if nh := lookupCellHead(gx+1, gy); nh >= 0 {
				weldHeadPair(c.head, nh)
			}
			if gy < math.MaxInt64 {
				if nh := lookupCellHead(gx+1, gy+1); nh >= 0 {
					weldHeadPair(c.head, nh)
				}
			}
		}
	}
	numNodes := numUniq
	var nodeID []int32
	var nodePts []Point
	if merged {
		if cap(sc.weldNodeID) < numUniq {
			sc.weldNodeID = make([]int32, numUniq)
		}
		nodeID = sc.weldNodeID[:numUniq]
		nodePts = sc.weldPoints[:0]
		for u := range numUniq {
			r := find(int32(u))
			if r == int32(u) {
				nodeID[u] = int32(len(nodePts))
				nodePts = append(nodePts, uniq[u])
			} else {
				nodeID[u] = nodeID[r]
			}
		}
		sc.weldPoints = nodePts
		numNodes = len(nodePts)
	}
	edgeSize := planarNextPow2(len(rawEdges) * 2)
	if cap(sc.edgeKeys) < edgeSize {
		sc.edgeKeys = make([]uint64, edgeSize)
	}
	edgeKeys := sc.edgeKeys[:edgeSize]
	clear(edgeKeys)
	if cap(sc.edgeSlots) < edgeSize {
		sc.edgeSlots = make([]int32, edgeSize)
	}
	edgeSlots := sc.edgeSlots[:edgeSize]
	edgeMask := uint64(edgeSize - 1)
	w := 0
	for i := range rawEdges {
		e := rawEdges[i]
		if merged {
			e.u = nodeID[e.u]
			e.v = nodeID[e.v]
		}
		if e.u == e.v {
			continue
		}
		if merged {
			e.a = nodePts[e.u]
			e.b = nodePts[e.v]
		}
		if e.u > e.v {
			e.u, e.v = e.v, e.u
			e.a, e.b = e.b, e.a
			e.leftNet = -e.leftNet
			e.rightNet = -e.rightNet
		}
		key := (uint64(uint32(e.u)) << 32) | uint64(uint32(e.v))
		h := (key ^ (key >> 33)) * 0xff51afd7ed558ccd
		slot := (h ^ (h >> 33)) & edgeMask
		for {
			cur := edgeKeys[slot]
			if cur == 0 {
				edgeKeys[slot] = key
				edgeSlots[slot] = int32(w)
				rawEdges[w] = e
				w++
				break
			}
			if cur == key {
				idx := edgeSlots[slot]
				rawEdges[idx].leftNet += e.leftNet
				rawEdges[idx].rightNet += e.rightNet
				break
			}
			slot = (slot + 1) & edgeMask
		}
	}
	return rawEdges[:w], numNodes
}

// collectPlanarIntersections 使用Y桶分治、桶内X有序活动边表与超长边分流高效收集全部线段交点切分事件
// 入参: all 全部原始线段切片（会被按minY/minX原地重排）, bboxEps 包围盒相交扩张容差, colTol 共线距离容差, sc 复用工作区
// 返回: []splitEvent 扁平交点切分事件表
func collectPlanarIntersections(all []polySeg, bboxEps, colTol float64, sc *planarBoolScratch) []splitEvent {
	eps := bboxEps
	n := len(all)
	if cap(sc.events) < n*2 {
		sc.events = make([]splitEvent, 0, n*2)
	}
	events := sc.events[:0]
	if n <= 1 {
		return events
	}
	if n <= 64 {
		slices.SortFunc(all, func(x, y polySeg) int {
			if c := cmp.Compare(x.minY, y.minY); c != 0 {
				return c
			}
			return cmp.Compare(x.minX, y.minX)
		})
		for i := range n {
			si := all[i]
			for j := i + 1; j < n; j++ {
				sj := all[j]
				if sj.minY > si.maxY+eps {
					break
				}
				if sj.maxX < si.minX-eps || sj.minX > si.maxX+eps {
					continue
				}
				collectSegmentSplits(si, sj, int32(i), int32(j), colTol, &events)
			}
		}
		return events
	}
	minY, maxY := all[0].minY, all[0].maxY
	for i := 1; i < n; i++ {
		if all[i].minY < minY {
			minY = all[i].minY
		}
		if all[i].maxY > maxY {
			maxY = all[i].maxY
		}
	}
	if maxY-minY <= eps {
		slices.SortFunc(all, func(x, y polySeg) int {
			if c := cmp.Compare(x.minX, y.minX); c != 0 {
				return c
			}
			return cmp.Compare(x.minY, y.minY)
		})
		for i := range n {
			si := all[i]
			for j := i + 1; j < n; j++ {
				sj := all[j]
				if sj.minX > si.maxX+eps {
					break
				}
				collectSegmentSplits(si, sj, int32(i), int32(j), colTol, &events)
			}
		}
		return events
	}
	numBuckets := min(max(n/4, 16), 1024)
	invBucket := float64(numBuckets) / (maxY - minY)
	bucketFor := func(y float64) int32 {
		b := int(math.Floor((y - minY) * invBucket))
		if b < 0 {
			return 0
		}
		if b >= numBuckets {
			return int32(numBuckets - 1)
		}
		return int32(b)
	}
	const longSpanThreshold = 16
	if cap(sc.segB0) < n {
		sc.segB0 = make([]int32, n)
	}
	if cap(sc.segB1) < n {
		sc.segB1 = make([]int32, n)
	}
	if cap(sc.counts) < numBuckets {
		sc.counts = make([]int32, numBuckets)
	}
	segB0 := sc.segB0[:n]
	segB1 := sc.segB1[:n]
	counts := sc.counts[:numBuckets]
	clear(counts)
	longSegs := sc.longSegs[:0]
	totalShort := int32(0)
	for i := range n {
		b0 := bucketFor(all[i].minY - eps)
		b1 := bucketFor(all[i].maxY + eps)
		segB0[i] = b0
		segB1[i] = b1
		if b1-b0 >= longSpanThreshold {
			longSegs = append(longSegs, int32(i))
			continue
		}
		for b := b0; b <= b1; b++ {
			counts[b]++
		}
		totalShort += b1 - b0 + 1
	}
	sc.longSegs = longSegs
	if totalShort > 0 {
		if cap(sc.offsets) < numBuckets+1 {
			sc.offsets = make([]int32, numBuckets+1)
		}
		offsets := sc.offsets[:numBuckets+1]
		offsets[0] = 0
		for b := range numBuckets {
			offsets[b+1] = offsets[b] + counts[b]
		}
		if cap(sc.cursor) < numBuckets {
			sc.cursor = make([]int32, numBuckets)
		}
		cursor := sc.cursor[:numBuckets]
		copy(cursor, offsets[:numBuckets])
		if cap(sc.flat) < int(totalShort) {
			sc.flat = make([]int32, totalShort)
		}
		flat := sc.flat[:totalShort]
		for i := range n {
			b0, b1 := segB0[i], segB1[i]
			if b1-b0 >= longSpanThreshold {
				continue
			}
			for b := b0; b <= b1; b++ {
				flat[cursor[b]] = int32(i)
				cursor[b]++
			}
		}
		active := sc.active[:0]
		for b := range numBuckets {
			bucket := flat[offsets[b]:offsets[b+1]]
			if len(bucket) <= 1 {
				continue
			}
			slices.SortFunc(bucket, func(ia, ib int32) int {
				if c := cmp.Compare(all[ia].minX, all[ib].minX); c != 0 {
					return c
				}
				return cmp.Compare(ia, ib)
			})
			active = active[:0]
			bi := int32(b)
			for _, idxA := range bucket {
				sa := all[idxA]
				minXA := sa.minX - eps
				b0A := segB0[idxA]
				w := 0
				for _, idxB := range active {
					sb := all[idxB]
					if sb.maxX < minXA {
						continue
					}
					active[w] = idxB
					w++
					if sa.maxY < sb.minY-eps || sa.minY > sb.maxY+eps {
						continue
					}
					owner := b0A
					if segB0[idxB] > owner {
						owner = segB0[idxB]
					}
					if owner != bi {
						continue
					}
					collectSegmentSplits(sa, sb, idxA, idxB, colTol, &events)
				}
				active = append(active[:w], idxA)
			}
		}
		sc.active = active
	}
	if len(longSegs) > 0 {
		slices.SortFunc(longSegs, func(ia, ib int32) int {
			if c := cmp.Compare(all[ia].minX, all[ib].minX); c != 0 {
				return c
			}
			return cmp.Compare(ia, ib)
		})
		for i := range len(longSegs) {
			idxA := longSegs[i]
			sa := all[idxA]
			maxXA := sa.maxX + eps
			for j := i + 1; j < len(longSegs); j++ {
				idxB := longSegs[j]
				sb := all[idxB]
				if sb.minX > maxXA {
					break
				}
				if sb.maxY < sa.minY-eps || sb.minY > sa.maxY+eps {
					continue
				}
				collectSegmentSplits(sa, sb, idxA, idxB, colTol, &events)
			}
		}
		if totalShort > 0 {
			if cap(sc.prefMaxX) < len(longSegs) {
				sc.prefMaxX = make([]float64, len(longSegs))
			}
			prefMaxX := sc.prefMaxX[:len(longSegs)]
			curMax := math.Inf(-1)
			for i, idx := range longSegs {
				if all[idx].maxX > curMax {
					curMax = all[idx].maxX
				}
				prefMaxX[i] = curMax
			}
			for i := range n {
				if segB1[i]-segB0[i] >= longSpanThreshold {
					continue
				}
				sa := all[i]
				qMinX := sa.minX - eps
				qMaxX := sa.maxX + eps
				lo, hi := 0, len(longSegs)
				for lo < hi {
					mid := int(uint(lo+hi) >> 1)
					if all[longSegs[mid]].minX <= qMaxX {
						lo = mid + 1
					} else {
						hi = mid
					}
				}
				for k := lo - 1; k >= 0; k-- {
					if prefMaxX[k] < qMinX {
						break
					}
					idxB := longSegs[k]
					sb := all[idxB]
					if sb.maxX < qMinX || sb.maxY < sa.minY-eps || sb.minY > sa.maxY+eps {
						continue
					}
					collectSegmentSplits(sa, sb, int32(i), idxB, colTol, &events)
				}
			}
		}
	}
	return events
}

// collectSegmentSplits 计算两线段交点及共线重叠端点参数与共享坐标并追加到扁平切分事件表
// 入参: s1 线段1, s2 线段2, i1 线段1索引, i2 线段2索引, colTol 共线距离容差, events 扁平切分事件切片指针
func collectSegmentSplits(s1, s2 polySeg, i1, i2 int32, colTol float64, events *[]splitEvent) {
	d1 := s1.b.Sub(s1.a)
	d2 := s2.b.Sub(s2.a)
	l1 := d1.LenSq()
	l2 := d2.LenSq()
	if l1 == 0 || l2 == 0 {
		return
	}
	den := d1.Cross(d2)
	diff := s2.a.Sub(s1.a)
	if den*den > 1e-24*l1*l2 {
		u := diff.Cross(d2) / den
		v := diff.Cross(d1) / den
		if u >= -1e-9 && u <= 1+1e-9 && v >= -1e-9 && v <= 1+1e-9 {
			in1 := u > 1e-9 && u < 1-1e-9
			in2 := v > 1e-9 && v < 1-1e-9
			if !in1 && !in2 {
				return
			}
			var pt Point
			switch {
			case u <= 1e-9:
				pt = s1.a
			case u >= 1-1e-9:
				pt = s1.b
			case v <= 1e-9:
				pt = s2.a
			case v >= 1-1e-9:
				pt = s2.b
			default:
				pt = s1.a.Lerp(s1.b, u)
				if s1.a.X == s1.b.X {
					pt.X = s1.a.X
				} else if s2.a.X == s2.b.X {
					pt.X = s2.a.X
				}
				if s1.a.Y == s1.b.Y {
					pt.Y = s1.a.Y
				} else if s2.a.Y == s2.b.Y {
					pt.Y = s2.a.Y
				}
			}
			if in1 {
				*events = append(*events, splitEvent{segIdx: i1, t: u, pt: pt})
			}
			if in2 {
				*events = append(*events, splitEvent{segIdx: i2, t: v, pt: pt})
			}
		}
		return
	}
	if math.Abs(diff.Cross(d1)) > colTol*d1.Len() {
		return
	}
	for _, pt := range [2]Point{s2.a, s2.b} {
		if u := pt.Sub(s1.a).Dot(d1) / l1; u > 1e-9 && u < 1-1e-9 {
			*events = append(*events, splitEvent{segIdx: i1, t: u, pt: pt})
		}
	}
	for _, pt := range [2]Point{s1.a, s1.b} {
		if v := pt.Sub(s2.a).Dot(d2) / l2; v > 1e-9 && v < 1-1e-9 {
			*events = append(*events, splitEvent{segIdx: i2, t: v, pt: pt})
		}
	}
}

// buildWindingIndex 从焊接对齐的去重原子边构建规范化向上Y-Band CSR条带绕数索引
// 入参: edges 焊接去重后的原子边切片, rightSide 是否提取右操作数边集, offsetsBuf 复用偏移缓冲指针, segsBuf 复用边缓冲指针, countsBuf 复用计数缓冲指针, cursorBuf 复用游标缓冲指针
// 返回: windingIndex 紧凑条带绕数索引
func buildWindingIndex(edges []atomicEdge, rightSide bool, offsetsBuf *[]int32, segsBuf *[]windSeg, countsBuf, cursorBuf *[]int32) windingIndex {
	if len(edges) == 0 {
		return windingIndex{}
	}
	minY, maxY := math.Inf(1), math.Inf(-1)
	cnt := 0
	for _, e := range edges {
		net := e.leftNet
		if rightSide {
			net = e.rightNet
		}
		if net == 0 || e.a.Y == e.b.Y {
			continue
		}
		cnt++
		loY, hiY := e.a.Y, e.b.Y
		if loY > hiY {
			loY, hiY = hiY, loY
		}
		if loY < minY {
			minY = loY
		}
		if hiY > maxY {
			maxY = hiY
		}
	}
	if cnt == 0 {
		return windingIndex{}
	}
	bands := min(max(cnt/2, 1), 2048)
	if cnt <= 16 || maxY <= minY {
		bands = 1
	}
	makeWindSeg := func(e atomicEdge, net int32) windSeg {
		if e.a.Y < e.b.Y {
			return windSeg{ax: e.a.X, ay: e.a.Y, bx: e.b.X, by: e.b.Y, minX: min(e.a.X, e.b.X), u: e.u, v: e.v, w: net}
		}
		return windSeg{ax: e.b.X, ay: e.b.Y, bx: e.a.X, by: e.a.Y, minX: min(e.a.X, e.b.X), u: e.u, v: e.v, w: -net}
	}
	if bands == 1 {
		if cap(*segsBuf) < cnt {
			*segsBuf = make([]windSeg, 0, cnt)
		}
		out := (*segsBuf)[:0]
		for _, e := range edges {
			net := e.leftNet
			if rightSide {
				net = e.rightNet
			}
			if net == 0 || e.a.Y == e.b.Y {
				continue
			}
			out = append(out, makeWindSeg(e, net))
		}
		*segsBuf = out
		slices.SortFunc(out, func(x, y windSeg) int {
			return cmp.Compare(x.minX, y.minX)
		})
		if cap(*offsetsBuf) < 2 {
			*offsetsBuf = make([]int32, 2)
		}
		offs := (*offsetsBuf)[:2]
		offs[0], offs[1] = 0, int32(len(out))
		return windingIndex{minY: minY, maxY: maxY, bands: 1, offsets: offs, segs: out}
	}
	var idx windingIndex
	var counts []int32
	var total int32
	for {
		idx = windingIndex{minY: minY, maxY: maxY, invBand: float64(bands) / (maxY - minY), bands: bands}
		if cap(*countsBuf) < bands {
			*countsBuf = make([]int32, bands)
		}
		counts = (*countsBuf)[:bands]
		clear(counts)
		total = 0
		for _, e := range edges {
			net := e.leftNet
			if rightSide {
				net = e.rightNet
			}
			if net == 0 || e.a.Y == e.b.Y {
				continue
			}
			loY, hiY := e.a.Y, e.b.Y
			if loY > hiY {
				loY, hiY = hiY, loY
			}
			b0 := idx.bandFor(loY)
			b1 := idx.bandFor(hiY)
			for b := b0; b <= b1; b++ {
				counts[b]++
			}
			total += int32(b1 - b0 + 1)
		}
		if bands <= 64 || int(total) <= cnt*16 {
			break
		}
		bands = max(bands/2, 64)
	}
	if cap(*offsetsBuf) < bands+1 {
		*offsetsBuf = make([]int32, bands+1)
	}
	offsets := (*offsetsBuf)[:bands+1]
	offsets[0] = 0
	for b := range bands {
		offsets[b+1] = offsets[b] + counts[b]
	}
	if cap(*cursorBuf) < bands {
		*cursorBuf = make([]int32, bands)
	}
	cursor := (*cursorBuf)[:bands]
	copy(cursor, offsets[:bands])
	if cap(*segsBuf) < int(total) {
		*segsBuf = make([]windSeg, total)
	}
	flat := (*segsBuf)[:total]
	for _, e := range edges {
		net := e.leftNet
		if rightSide {
			net = e.rightNet
		}
		if net == 0 || e.a.Y == e.b.Y {
			continue
		}
		ws := makeWindSeg(e, net)
		b0 := idx.bandFor(ws.ay)
		b1 := idx.bandFor(ws.by)
		for b := b0; b <= b1; b++ {
			flat[cursor[b]] = ws
			cursor[b]++
		}
	}
	for b := range bands {
		bandSlice := flat[offsets[b]:offsets[b+1]]
		if len(bandSlice) > 1 {
			slices.SortFunc(bandSlice, func(x, y windSeg) int {
				return cmp.Compare(x.minX, y.minX)
			})
		}
	}
	idx.offsets = offsets
	idx.segs = flat
	return idx
}

// windUpperBound 在按minX升序排列的条带边切片上二分查找首个minX大于x的位置
// 入参: segs 按minX升序排列的边切片, x 查询横坐标上限
// 返回: int 有效前缀长度
func windUpperBound(segs []windSeg, x float64) int {
	lo, hi := 0, len(segs)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if segs[mid].minX <= x {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	return lo
}

// stitchDirectedEdges 基于顶点出边CSR分桶构建O(1)邻接偏移并将边界边串接为简化闭合轮廓路径
// 入参: kept 边界有向边集合, numNodes 顶点总数, sc 复用工作区
// 返回: Path 闭合轮廓路径
func stitchDirectedEdges(kept []directedEdge, numNodes int, sc *planarBoolScratch) Path {
	if len(kept) == 0 || numNodes == 0 {
		return Path{}
	}
	if cap(sc.nodeOff) < numNodes+1 {
		sc.nodeOff = make([]int32, numNodes+1)
	}
	nodeOff := sc.nodeOff[:numNodes+1]
	clear(nodeOff)
	for i := range kept {
		nodeOff[kept[i].u+1]++
	}
	for vid := range numNodes {
		nodeOff[vid+1] += nodeOff[vid]
	}
	if cap(sc.nodeCursor) < numNodes {
		sc.nodeCursor = make([]int32, numNodes)
	}
	nodeCursor := sc.nodeCursor[:numNodes]
	copy(nodeCursor, nodeOff[:numNodes])
	if cap(sc.sortedKept) < len(kept) {
		sc.sortedKept = make([]directedEdge, len(kept))
	}
	edges := sc.sortedKept[:len(kept)]
	for i := range kept {
		u := kept[i].u
		pos := nodeCursor[u]
		edges[pos] = kept[i]
		nodeCursor[u] = pos + 1
	}
	out := PathBuilder{
		verbs:  make([]Verb, 0, len(edges)+len(edges)/3+4),
		points: make([]Point, 0, len(edges)),
	}
	loop := sc.loop[:0]
	cleaned := sc.cleaned[:0]
	for startIdx := range edges {
		if edges[startIdx].used {
			continue
		}
		loop = loop[:0]
		curIdx := startIdx
		startNode := edges[curIdx].u
		closed := false
		for !edges[curIdx].used {
			edges[curIdx].used = true
			loop = append(loop, edges[curIdx].a)
			nextNode := edges[curIdx].v
			if nextNode == startNode {
				closed = true
				break
			}
			inAngle := edges[curIdx].angle + math.Pi
			bestIdx := -1
			bestTurn := math.MaxFloat64
			eStart, eEnd := int(nodeOff[nextNode]), int(nodeOff[nextNode+1])
			for ci := eStart; ci < eEnd; ci++ {
				if edges[ci].used {
					continue
				}
				turn := edges[ci].angle - inAngle
				for turn <= 0 {
					turn += 2 * math.Pi
				}
				for turn > 2*math.Pi {
					turn -= 2 * math.Pi
				}
				if turn < bestTurn || (turn == bestTurn && (bestIdx < 0 || edges[ci].v < edges[bestIdx].v)) {
					bestTurn = turn
					bestIdx = ci
				}
			}
			if bestIdx < 0 {
				break
			}
			curIdx = bestIdx
		}
		if !closed {
			continue
		}
		cleaned = simplifyCollinearLoopInto(loop, cleaned[:0])
		if len(cleaned) >= 3 {
			out.MoveTo(cleaned[0])
			for i := 1; i < len(cleaned); i++ {
				out.LineTo(cleaned[i])
			}
			out.Close()
		}
	}
	sc.loop = loop
	sc.cleaned = cleaned
	return out.takePath()
}

// simplifyCollinearLoop 合并闭合轮廓中连续共线的多余中间顶点
// 入参: pts 原始闭合顶点序列
// 返回: []Point 简化后的闭合顶点序列
func simplifyCollinearLoop(pts []Point) []Point {
	if len(pts) < 3 {
		return pts
	}
	return simplifyCollinearLoopInto(pts, make([]Point, 0, len(pts)))
}

// simplifyCollinearLoopInto 将去除连续共线中间顶点后的闭合轮廓写入复用切片
// 入参: pts 原始闭合顶点序列, dst 复用输出切片
// 返回: []Point 简化后的闭合顶点序列
func simplifyCollinearLoopInto(pts, dst []Point) []Point {
	if len(pts) < 3 {
		return append(dst[:0], pts...)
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
	n := len(pts)
	for i := range n {
		prev := pts[(i+n-1)%n]
		cur := pts[i]
		next := pts[(i+1)%n]
		d1 := cur.Sub(prev)
		d2 := next.Sub(cur)
		l1 := d1.LenSq()
		if l1 <= epsSq {
			continue
		}
		l2 := d2.LenSq()
		if math.Abs(d1.Cross(d2)) <= 1e-10*math.Sqrt(l1*l2) && d1.Dot(d2) > 0 {
			continue
		}
		out = append(out, cur)
	}
	return out
}

// clipLinearPathByConvex 对纯直线多子路径逐轮廓执行凸窗口裁剪并归整为非零区域
// 入参: subject 待裁剪纯直线路径, window 凸窗口顶点, tol 归整容差
// 返回: Path 裁剪结果, bool 是否成功命中快路径
func clipLinearPathByConvex(subject Path, window []Point, tol float64) (Path, bool) {
	polys, ok := subject.linearContours()
	if !ok {
		return Path{}, false
	}
	var b PathBuilder
	count := 0
	var singlePts []Point
	for _, poly := range polys {
		pts, clippedOK := ClipConvexPolygon(poly, window)
		if !clippedOK {
			return Path{}, false
		}
		if len(pts) >= 3 {
			b.MoveTo(pts[0])
			for _, pt := range pts[1:] {
				b.LineTo(pt)
			}
			b.Close()
			count++
			if count == 1 {
				singlePts = pts
			}
		}
	}
	if count == 0 {
		return Path{}, true
	}
	if count == 1 && IsConvexPolygon(singlePts) {
		return normalizeConvexLoop(singlePts), true
	}
	res, err := Simplify(b.takePath(), FillNonZero, tol)
	if err != nil {
		return Path{}, false
	}
	return res, true
}

// hasNonCollinearPoints 判断顶点序列是否存在非共线三点
// 入参: pts 顶点序列
// 返回: bool 是否存在非共线三点
func hasNonCollinearPoints(pts []Point) bool {
	if len(pts) < 3 {
		return false
	}
	p0 := pts[0]
	var base Point
	baseLenSq := 0.0
	start := 1
	for start < len(pts) {
		d := pts[start].Sub(p0)
		if l2 := d.LenSq(); l2 > 1e-24 {
			base = d
			baseLenSq = l2
			start++
			break
		}
		start++
	}
	if baseLenSq == 0 {
		return false
	}
	for i := start; i < len(pts); i++ {
		d := pts[i].Sub(p0)
		l2 := d.LenSq()
		if l2 <= 1e-24 {
			continue
		}
		c := base.Cross(d)
		if c*c > 1e-18*baseLenSq*l2 {
			return true
		}
	}
	return false
}

// clipPolyToRect 使用展开的4遍轴对齐Sutherland-Hodgman半平面裁剪多边形并持久化复用工作切片
// 入参: poly 输入多边形顶点, r 轴对齐裁剪矩形, scratchA, scratchB 乒乓工作切片指针
// 返回: []Point 裁剪后的顶点序列
func clipPolyToRect(poly []Point, r Rect, scratchA, scratchB *[]Point) []Point {
	in := poly
	dst := (*scratchA)[:0]
	prev := in[len(in)-1]
	prevIn := prev.X >= r.Min.X
	for _, cur := range in {
		curIn := cur.X >= r.Min.X
		if curIn {
			if !prevIn {
				t := (r.Min.X - prev.X) / (cur.X - prev.X)
				dst = append(dst, Point{X: r.Min.X, Y: prev.Y + t*(cur.Y-prev.Y)})
			}
			dst = append(dst, cur)
		} else if prevIn {
			t := (r.Min.X - prev.X) / (cur.X - prev.X)
			dst = append(dst, Point{X: r.Min.X, Y: prev.Y + t*(cur.Y-prev.Y)})
		}
		prev, prevIn = cur, curIn
	}
	*scratchA = dst
	if len(dst) < 3 {
		return nil
	}
	in = dst
	dst = (*scratchB)[:0]
	prev = in[len(in)-1]
	prevIn = prev.X <= r.Max.X
	for _, cur := range in {
		curIn := cur.X <= r.Max.X
		if curIn {
			if !prevIn {
				t := (r.Max.X - prev.X) / (cur.X - prev.X)
				dst = append(dst, Point{X: r.Max.X, Y: prev.Y + t*(cur.Y-prev.Y)})
			}
			dst = append(dst, cur)
		} else if prevIn {
			t := (r.Max.X - prev.X) / (cur.X - prev.X)
			dst = append(dst, Point{X: r.Max.X, Y: prev.Y + t*(cur.Y-prev.Y)})
		}
		prev, prevIn = cur, curIn
	}
	*scratchB = dst
	if len(dst) < 3 {
		return nil
	}
	in = dst
	dst = (*scratchA)[:0]
	prev = in[len(in)-1]
	prevIn = prev.Y >= r.Min.Y
	for _, cur := range in {
		curIn := cur.Y >= r.Min.Y
		if curIn {
			if !prevIn {
				t := (r.Min.Y - prev.Y) / (cur.Y - prev.Y)
				dst = append(dst, Point{X: prev.X + t*(cur.X-prev.X), Y: r.Min.Y})
			}
			dst = append(dst, cur)
		} else if prevIn {
			t := (r.Min.Y - prev.Y) / (cur.Y - prev.Y)
			dst = append(dst, Point{X: prev.X + t*(cur.X-prev.X), Y: r.Min.Y})
		}
		prev, prevIn = cur, curIn
	}
	*scratchA = dst
	if len(dst) < 3 {
		return nil
	}
	in = dst
	dst = (*scratchB)[:0]
	prev = in[len(in)-1]
	prevIn = prev.Y <= r.Max.Y
	for _, cur := range in {
		curIn := cur.Y <= r.Max.Y
		if curIn {
			if !prevIn {
				t := (r.Max.Y - prev.Y) / (cur.Y - prev.Y)
				dst = append(dst, Point{X: prev.X + t*(cur.X-prev.X), Y: r.Max.Y})
			}
			dst = append(dst, cur)
		} else if prevIn {
			t := (r.Max.Y - prev.Y) / (cur.Y - prev.Y)
			dst = append(dst, Point{X: prev.X + t*(cur.X-prev.X), Y: r.Max.Y})
		}
		prev, prevIn = cur, curIn
	}
	*scratchB = dst
	return dst
}

// polyDegenerateArea 按多边形局部跨度尺度判定2倍有向面积是否退化为零或非有限值
// 入参: pts 多边形顶点序列, area2 2倍有向面积
// 返回: bool 是否退化
func polyDegenerateArea(pts []Point, area2 float64) bool {
	if len(pts) < 3 || math.IsNaN(area2) || math.IsInf(area2, 0) || area2 == 0 {
		return true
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
	span := max(maxX-minX, maxY-minY)
	if span <= 0 {
		return true
	}
	return math.Abs(area2) <= span*span*1e-12
}

// signedPolyArea 按首点平移计算多边形2倍有向面积以保持大坐标数值稳定
// 入参: pts 闭合多边形顶点
// 返回: float64 2倍有向面积
func signedPolyArea(pts []Point) float64 {
	if len(pts) < 3 {
		return 0
	}
	ox, oy := pts[0].X, pts[0].Y
	sum := 0.0
	for i := 1; i+1 < len(pts); i++ {
		x1, y1 := pts[i].X-ox, pts[i].Y-oy
		x2, y2 := pts[i+1].X-ox, pts[i+1].Y-oy
		sum += x1*y2 - y1*x2
	}
	return sum
}

// convexWindSign 按局部平移坐标计算多边形有向面积符号，避免大坐标抵消误差
// 入参: poly 多边形顶点
// 返回: float64 绕向符号（1/-1/0）
func convexWindSign(poly []Point) float64 {
	area := signedPolyArea(poly)
	if area > 0 {
		return 1
	}
	if area < 0 {
		return -1
	}
	return 0
}

// convexDistance 按浮点乘法相对误差界计算点到有向直线的距离，精确识别共线点
// 入参: start 边起点, point 待测点, dx 横向单位分量, dy 纵向单位分量
// 返回: float64 有向距离
func convexDistance(start, point Point, dx, dy float64) float64 {
	x, y := point.X-start.X, point.Y-start.Y
	distance := math.FMA(dx, y, -dy*x)
	errorBound := (math.Abs(dx*y) + math.Abs(dy*x)) * 0x1p-49
	if !math.IsNaN(errorBound) && !math.IsInf(errorBound, 0) && math.Abs(distance) <= errorBound {
		return 0
	}
	return distance
}

// bandFor 计算Y坐标所属的CSR条带索引
// 入参: y 纵坐标
// 返回: int 条带索引
func (w *windingIndex) bandFor(y float64) int {
	if w.bands <= 1 {
		return 0
	}
	b := int(math.Floor((y - w.minY) * w.invBand))
	if b < 0 {
		return 0
	}
	if b >= w.bands {
		return w.bands - 1
	}
	return b
}

// windingSkip 跳过指定重合边节点对，精确计算非水平边中点紧邻左侧的左射线环绕数
// 入参: p 边中点坐标, skipU 跳过的规范化起点编号, skipV 跳过的规范化终点编号
// 返回: int 紧邻左侧环绕数
func (w *windingIndex) windingSkip(p Point, skipU, skipV int32) int {
	if len(w.segs) == 0 || p.Y < w.minY || p.Y >= w.maxY {
		return 0
	}
	band := w.bandFor(p.Y)
	bandSegs := w.segs[w.offsets[band]:w.offsets[band+1]]
	if len(bandSegs) == 0 || bandSegs[0].minX > p.X {
		return 0
	}
	if len(bandSegs) > 32 {
		bandSegs = bandSegs[:windUpperBound(bandSegs, p.X)]
	}
	winding := 0
	for _, s := range bandSegs {
		if s.minX > p.X {
			break
		}
		if s.u == skipU && s.v == skipV {
			continue
		}
		if s.ay <= p.Y && p.Y < s.by && (s.bx-s.ax)*(p.Y-s.ay)-(p.X-s.ax)*(s.by-s.ay) < 0 {
			winding -= int(s.w)
		}
	}
	return winding
}

// windingHoriz 利用[ay,by)与(ay,by]半开区间极限精确计算水平及超近水平边上方(hiY+0+)与下方(loY-0+)的环绕数
// 入参: px 中点横坐标, loY 边下界纵坐标, hiY 边上界纵坐标, skipU 跳过的规范化起点编号, skipV 跳过的规范化终点编号
// 返回: int 紧邻上方环绕数, int 紧邻下方环绕数
func (w *windingIndex) windingHoriz(px, loY, hiY float64, skipU, skipV int32) (int, int) {
	if len(w.segs) == 0 || hiY < w.minY || loY > w.maxY {
		return 0, 0
	}
	wUp, wDown := 0, 0
	if hiY >= w.minY && hiY < w.maxY {
		band := w.bandFor(hiY)
		bandSegs := w.segs[w.offsets[band]:w.offsets[band+1]]
		if len(bandSegs) > 0 && bandSegs[0].minX <= px {
			if len(bandSegs) > 32 {
				bandSegs = bandSegs[:windUpperBound(bandSegs, px)]
			}
			for _, s := range bandSegs {
				if s.minX > px {
					break
				}
				if s.u == skipU && s.v == skipV {
					continue
				}
				if s.ay <= hiY && hiY < s.by && (s.bx-s.ax)*(hiY-s.ay)-(px-s.ax)*(s.by-s.ay) < 0 {
					wUp -= int(s.w)
				}
			}
		}
	}
	if loY > w.minY && loY <= w.maxY {
		band := w.bandFor(loY)
		bandSegs := w.segs[w.offsets[band]:w.offsets[band+1]]
		if len(bandSegs) > 0 && bandSegs[0].minX <= px {
			if len(bandSegs) > 32 {
				bandSegs = bandSegs[:windUpperBound(bandSegs, px)]
			}
			for _, s := range bandSegs {
				if s.minX > px {
					break
				}
				if s.u == skipU && s.v == skipV {
					continue
				}
				if s.ay < loY && loY <= s.by && (s.bx-s.ax)*(loY-s.ay)-(px-s.ax)*(s.by-s.ay) < 0 {
					wDown -= int(s.w)
				}
			}
		}
	}
	return wUp, wDown
}
