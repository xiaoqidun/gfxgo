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
	"cmp"
	"math"
	"slices"
)

// BoolOp 定义二维闭合区域布尔集合运算类型
type BoolOp uint8

// 路径布尔运算枚举
const (
	BoolUnion BoolOp = iota
	BoolIntersect
	BoolSubtract
	BoolXor
)

// polySeg 表示平面划分前的原始有向边段
type polySeg struct {
	a, b Point
	minX float64
	maxX float64
	minY float64
	maxY float64
}

// quantPt 表示量化网格整数坐标键，消除浮点微小漂移导致的拓扑断链
type quantPt struct {
	x, y int64
}

// atomicEdgeKey 以规范无向端点键合并重合原子边
type atomicEdgeKey struct {
	u, v quantPt
}

// atomicEdge 保存平面划分后互不相交的无向原子边
type atomicEdge struct {
	a, b Point
	u, v quantPt
}

// directedEdge 保存分类后保留的边界有向边
type directedEdge struct {
	u, v  quantPt
	a, b  Point
	angle float64
	used  bool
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
	segs := extractClosedSegments(path, tol)
	if len(segs) == 0 {
		return Path{}, nil
	}
	return runPlanarBool(segs, nil, func(wL, _ int) bool {
		if rule == FillEvenOdd {
			return (wL & 1) != 0
		}
		return wL != 0
	}), nil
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
	lb, rb := left.Bounds(), right.Bounds()
	if !lb.Overlaps(rb) {
		switch op {
		case BoolIntersect:
			return Path{}, nil
		case BoolSubtract:
			return Simplify(left, FillNonZero, tol)
		case BoolUnion, BoolXor:
			ls, _ := Simplify(left, FillNonZero, tol)
			rs, _ := Simplify(right, FillNonZero, tol)
			var b PathBuilder
			b.AddPath(ls, Identity())
			b.AddPath(rs, Identity())
			return b.Build(), nil
		}
	}
	leftSegs := extractClosedSegments(left, tol)
	rightSegs := extractClosedSegments(right, tol)
	if len(leftSegs) == 0 && len(rightSegs) == 0 {
		return Path{}, nil
	}
	return runPlanarBool(leftSegs, rightSegs, func(wL, wR int) bool {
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
	}), nil
}

// extractClosedSegments 将路径离散为闭合多边形的有向边列表
// 入参: path 源路径, tol 离散容差
// 返回: []polySeg 有向边列表
func extractClosedSegments(path Path, tol float64) []polySeg {
	subs := flattenSubpaths(path, tol)
	var out []polySeg
	for _, sp := range subs {
		pts := compactPolyline(sp.points, true)
		if len(pts) < 3 {
			continue
		}
		for i := range pts {
			a := pts[i]
			b := pts[(i+1)%len(pts)]
			if a.Dist(b) <= 1e-9 {
				continue
			}
			out = append(out, polySeg{
				a:    a,
				b:    b,
				minX: min(a.X, b.X),
				maxX: max(a.X, b.X),
				minY: min(a.Y, b.Y),
				maxY: max(a.Y, b.Y),
			})
		}
	}
	return out
}

// runPlanarBool 基于扫描线交点划分与环绕分类执行稳健布尔区域提取
// 入参: leftSegs 左路径边, rightSegs 右路径边, pred 区域归属谓词(左绕数,右绕数)
// 返回: Path 结果轮廓路径
func runPlanarBool(leftSegs, rightSegs []polySeg, pred func(wL, wR int) bool) Path {
	all := make([]polySeg, 0, len(leftSegs)+len(rightSegs))
	all = append(all, leftSegs...)
	all = append(all, rightSegs...)
	if len(all) == 0 {
		return Path{}
	}
	maxCoord := 1.0
	for _, s := range all {
		maxCoord = max(maxCoord, max(math.Abs(s.a.X), math.Abs(s.a.Y)))
		maxCoord = max(maxCoord, max(math.Abs(s.b.X), math.Abs(s.b.Y)))
	}
	gridScale := 1e6
	if maxCoord > 1e6 {
		gridScale = 1e12 / maxCoord
	}
	quantize := func(p Point) quantPt {
		return quantPt{x: int64(math.Round(p.X * gridScale)), y: int64(math.Round(p.Y * gridScale))}
	}
	slices.SortFunc(all, func(x, y polySeg) int {
		if c := cmp.Compare(x.minX, y.minX); c != 0 {
			return c
		}
		return cmp.Compare(x.minY, y.minY)
	})
	splits := make([][]float64, len(all))
	for i := range all {
		si := all[i]
		for j := i + 1; j < len(all); j++ {
			sj := all[j]
			if sj.minX > si.maxX+1e-9 {
				break
			}
			if sj.maxY < si.minY-1e-9 || sj.minY > si.maxY+1e-9 {
				continue
			}
			collectSegmentSplits(si, sj, &splits[i], &splits[j])
		}
	}
	edges := make(map[atomicEdgeKey]atomicEdge, len(all)*2)
	for i, s := range all {
		ts := splits[i]
		ts = append(ts, 0, 1)
		slices.Sort(ts)
		prevT := ts[0]
		for _, t := range ts[1:] {
			if t-prevT <= 1e-10 {
				continue
			}
			p0 := s.a.Lerp(s.b, prevT)
			p1 := s.a.Lerp(s.b, t)
			u, v := quantize(p0), quantize(p1)
			prevT = t
			if u == v {
				continue
			}
			key := makeAtomicKey(u, v)
			if _, ok := edges[key]; !ok {
				if key.u == u {
					edges[key] = atomicEdge{a: p0, b: p1, u: u, v: v}
				} else {
					edges[key] = atomicEdge{a: p1, b: p0, u: v, v: u}
				}
			}
		}
	}
	probeEps := max(1.0/gridScale*4.0, maxCoord*1e-8)
	var kept []directedEdge
	for _, e := range edges {
		dir := e.b.Sub(e.a)
		length := dir.Len()
		if length <= 1e-10 {
			continue
		}
		mid := e.a.Lerp(e.b, 0.5)
		eps := min(probeEps, length*0.1)
		n := Point{X: -dir.Y / length * eps, Y: dir.X / length * eps}
		pLeft := mid.Add(n)
		pRight := mid.Sub(n)
		inLeft := pred(segmentsWinding(leftSegs, pLeft), segmentsWinding(rightSegs, pLeft))
		inRight := pred(segmentsWinding(leftSegs, pRight), segmentsWinding(rightSegs, pRight))
		if inLeft == inRight {
			continue
		}
		if inLeft {
			kept = append(kept, directedEdge{u: e.u, v: e.v, a: e.a, b: e.b, angle: math.Atan2(e.b.Y-e.a.Y, e.b.X-e.a.X)})
		} else {
			kept = append(kept, directedEdge{u: e.v, v: e.u, a: e.b, b: e.a, angle: math.Atan2(e.a.Y-e.b.Y, e.a.X-e.b.X)})
		}
	}
	return stitchDirectedEdges(kept)
}

// collectSegmentSplits 计算两线段交点及共线重叠端点参数并记录到各自切分列表
// 入参: s1 线段1, s2 线段2, t1 线段1切分表, t2 线段2切分表
func collectSegmentSplits(s1, s2 polySeg, t1, t2 *[]float64) {
	d1 := s1.b.Sub(s1.a)
	d2 := s2.b.Sub(s2.a)
	den := d1.Cross(d2)
	diff := s2.a.Sub(s1.a)
	if math.Abs(den) > 1e-12 {
		u := diff.Cross(d2) / den
		v := diff.Cross(d1) / den
		if u >= -1e-9 && u <= 1+1e-9 && v >= -1e-9 && v <= 1+1e-9 {
			if u > 1e-9 && u < 1-1e-9 {
				*t1 = append(*t1, u)
			}
			if v > 1e-9 && v < 1-1e-9 {
				*t2 = append(*t2, v)
			}
		}
		return
	}
	if math.Abs(diff.Cross(d1)) > 1e-9*max(d1.Len(), 1) {
		return
	}
	l1 := d1.LenSq()
	l2 := d2.LenSq()
	if l1 > 1e-18 {
		for _, pt := range [2]Point{s2.a, s2.b} {
			if u := pt.Sub(s1.a).Dot(d1) / l1; u > 1e-9 && u < 1-1e-9 {
				*t1 = append(*t1, u)
			}
		}
	}
	if l2 > 1e-18 {
		for _, pt := range [2]Point{s1.a, s1.b} {
			if v := pt.Sub(s2.a).Dot(d2) / l2; v > 1e-9 && v < 1-1e-9 {
				*t2 = append(*t2, v)
			}
		}
	}
}

// makeAtomicKey 构造与方向无关的规范化原子边键
// 入参: u 端点1, v 端点2
// 返回: atomicEdgeKey 规范无向键
func makeAtomicKey(u, v quantPt) atomicEdgeKey {
	if u.x < v.x || (u.x == v.x && u.y <= v.y) {
		return atomicEdgeKey{u: u, v: v}
	}
	return atomicEdgeKey{u: v, v: u}
}

// segmentsWinding 使用精确非零环绕数判定测试点相对线段集合的内部绕数
// 入参: segs 闭合多边形边集, p 测试点
// 返回: int 环绕数
func segmentsWinding(segs []polySeg, p Point) int {
	winding := 0
	for _, s := range segs {
		if p.Y < s.minY || p.Y > s.maxY || s.a.Y == s.b.Y {
			continue
		}
		if s.a.Y <= p.Y {
			if s.b.Y > p.Y && (s.b.X-s.a.X)*(p.Y-s.a.Y)-(p.X-s.a.X)*(s.b.Y-s.a.Y) > 0 {
				winding++
			}
		} else if s.b.Y <= p.Y && (s.b.X-s.a.X)*(p.Y-s.a.Y)-(p.X-s.a.X)*(s.b.Y-s.a.Y) < 0 {
			winding--
		}
	}
	return winding
}

// stitchDirectedEdges 将保留的边界有向边按最紧转角串接为简化闭合轮廓路径
// 入参: edges 边界有向边集合
// 返回: Path 闭合轮廓路径
func stitchDirectedEdges(edges []directedEdge) Path {
	if len(edges) == 0 {
		return Path{}
	}
	adj := make(map[quantPt][]int, len(edges))
	for i := range edges {
		adj[edges[i].u] = append(adj[edges[i].u], i)
	}
	var out PathBuilder
	for startIdx := range edges {
		if edges[startIdx].used {
			continue
		}
		var loop []Point
		curIdx := startIdx
		startNode := edges[curIdx].u
		for !edges[curIdx].used {
			edges[curIdx].used = true
			loop = append(loop, edges[curIdx].a)
			nextNode := edges[curIdx].v
			if nextNode == startNode {
				break
			}
			inAngle := edges[curIdx].angle + math.Pi
			cands := adj[nextNode]
			bestIdx := -1
			bestTurn := math.MaxFloat64
			for _, ci := range cands {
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
				if turn < bestTurn {
					bestTurn = turn
					bestIdx = ci
				}
			}
			if bestIdx < 0 {
				loop = append(loop, edges[curIdx].b)
				break
			}
			curIdx = bestIdx
		}
		loop = simplifyCollinearLoop(loop)
		if len(loop) >= 3 {
			out.MoveTo(loop[0])
			for i := 1; i < len(loop); i++ {
				out.LineTo(loop[i])
			}
			out.Close()
		}
	}
	return out.Build()
}

// simplifyCollinearLoop 合并闭合轮廓中连续共线的多余中间顶点
// 入参: pts 原始闭合顶点序列
// 返回: []Point 简化后的闭合顶点序列
func simplifyCollinearLoop(pts []Point) []Point {
	if len(pts) < 3 {
		return pts
	}
	out := make([]Point, 0, len(pts))
	n := len(pts)
	for i := range n {
		prev := pts[(i+n-1)%n]
		cur := pts[i]
		next := pts[(i+1)%n]
		d1 := cur.Sub(prev)
		d2 := next.Sub(cur)
		if d1.LenSq() <= 1e-18 {
			continue
		}
		if math.Abs(d1.Cross(d2)) <= 1e-10*math.Sqrt(d1.LenSq()*d2.LenSq()) && d1.Dot(d2) > 0 {
			continue
		}
		out = append(out, cur)
	}
	return out
}
