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

import "math"

// bezierFwdDiffMaxSteps 定义贝塞尔曲线前向差分快路径的误差等价步数阈值，超出后无缝回退精确自适应细分
const (
	bezierFwdDiffMaxSteps = 256
	curveMaxSubdivDepth   = 48
)

// EvalQuad 计算二次贝塞尔曲线在参数t处的坐标
// 入参: p0 起点, p1 控制点, p2 终点, t 参数[0,1]
// 返回: Point 曲线点
func EvalQuad(p0, p1, p2 Point, t float64) Point {
	u := 1 - t
	return Point{
		X: u*u*p0.X + 2*u*t*p1.X + t*t*p2.X,
		Y: u*u*p0.Y + 2*u*t*p1.Y + t*t*p2.Y,
	}
}

// EvalCubic 计算三次贝塞尔曲线在参数t处的坐标
// 入参: p0 起点, p1 控制点1, p2 控制点2, p3 终点, t 参数[0,1]
// 返回: Point 曲线点
func EvalCubic(p0, p1, p2, p3 Point, t float64) Point {
	u := 1 - t
	uu, tt := u*u, t*t
	return Point{
		X: uu*u*p0.X + 3*uu*t*p1.X + 3*u*tt*p2.X + tt*t*p3.X,
		Y: uu*u*p0.Y + 3*uu*t*p1.Y + 3*u*tt*p2.Y + tt*t*p3.Y,
	}
}

// EvalConic 计算有理二次贝塞尔曲线（Conic）在参数t处的坐标
// 入参: p0 起点, p1 控制点, p2 终点, w 控制点权重, t 参数[0,1]
// 返回: Point 曲线点
func EvalConic(p0, p1, p2 Point, w, t float64) Point {
	u := 1 - t
	uu, twoUTw, tt := u*u, 2*u*t*w, t*t
	den := uu + twoUTw + tt
	if math.Abs(den) <= 1e-18 {
		return p0.Lerp(p2, t)
	}
	return Point{
		X: (uu*p0.X + twoUTw*p1.X + tt*p2.X) / den,
		Y: (uu*p0.Y + twoUTw*p1.Y + tt*p2.Y) / den,
	}
}

// QuadBounds 计算二次贝塞尔曲线的精确紧密包围盒
// 入参: p0 起点, p1 控制点, p2 终点
// 返回: Rect 紧密包围盒
func QuadBounds(p0, p1, p2 Point) Rect {
	r := Rect{Min: p0, Max: p0}.UnionPoint(p2)
	if den := p0.X - 2*p1.X + p2.X; math.Abs(den) > 1e-15 {
		if t := (p0.X - p1.X) / den; t > 0 && t < 1 {
			r = r.UnionPoint(EvalQuad(p0, p1, p2, t))
		}
	}
	if den := p0.Y - 2*p1.Y + p2.Y; math.Abs(den) > 1e-15 {
		if t := (p0.Y - p1.Y) / den; t > 0 && t < 1 {
			r = r.UnionPoint(EvalQuad(p0, p1, p2, t))
		}
	}
	return r
}

// CubicBounds 计算三次贝塞尔曲线的精确紧密包围盒
// 入参: p0 起点, p1 控制点1, p2 控制点2, p3 终点
// 返回: Rect 紧密包围盒
func CubicBounds(p0, p1, p2, p3 Point) Rect {
	r := Rect{Min: p0, Max: p0}.UnionPoint(p3)
	rx, nx := cubicExtrema(p0.X, p1.X, p2.X, p3.X)
	for i := range nx {
		r = r.UnionPoint(EvalCubic(p0, p1, p2, p3, rx[i]))
	}
	ry, ny := cubicExtrema(p0.Y, p1.Y, p2.Y, p3.Y)
	for i := range ny {
		r = r.UnionPoint(EvalCubic(p0, p1, p2, p3, ry[i]))
	}
	return r
}

// ConicBounds 计算有理二次曲线的精确紧密包围盒
// 入参: p0 起点, p1 控制点, p2 终点, w 权重
// 返回: Rect 紧密包围盒
func ConicBounds(p0, p1, p2 Point, w float64) Rect {
	r := Rect{Min: p0, Max: p0}.UnionPoint(p2)
	if w <= 0 {
		return r
	}
	r = r.UnionPoint(EvalConic(p0, p1, p2, w, 0.5))
	rx, nx := conicExtrema(p0.X, p1.X, p2.X, w)
	for i := range nx {
		r = r.UnionPoint(EvalConic(p0, p1, p2, w, rx[i]))
	}
	ry, ny := conicExtrema(p0.Y, p1.Y, p2.Y, w)
	for i := range ny {
		r = r.UnionPoint(EvalConic(p0, p1, p2, w, ry[i]))
	}
	return r
}

// FlattenQuad 在误差等价步数内走前向差分快路、超范围无缝回退自适应精确细分将二次贝塞尔细分为折线点流
// 入参: p0 起点, p1 控制点, p2 终点, tol 弦高容差, emit 顶点输出回调（不含起点）
func FlattenQuad(p0, p1, p2 Point, tol float64, emit func(Point)) {
	if tol <= 0 {
		tol = DefaultTolerance
	}
	ax := p0.X - 2*p1.X + p2.X
	ay := p0.Y - 2*p1.Y + p2.Y
	n := quadFlatSteps(ax*ax+ay*ay, tol)
	if n <= 1 {
		emit(p2)
		return
	}
	if n > bezierFwdDiffMaxSteps {
		subdivideQuadExact(p0, p1, p2, tol*tol*16, 0, emit)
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
		emit(Point{X: x, Y: y})
	}
	emit(p2)
}

// FlattenCubic 在误差等价步数内走前向差分快路、超范围无缝回退自适应精确细分将三次贝塞尔细分为折线点流
// 入参: p0 起点, p1 控制点1, p2 控制点2, p3 终点, tol 弦高容差, emit 顶点输出回调（不含起点）
func FlattenCubic(p0, p1, p2, p3 Point, tol float64, emit func(Point)) {
	if tol <= 0 {
		tol = DefaultTolerance
	}
	d1x := p0.X - 2*p1.X + p2.X
	d1y := p0.Y - 2*p1.Y + p2.Y
	d2x := p1.X - 2*p2.X + p3.X
	d2y := p1.Y - 2*p2.Y + p3.Y
	n := cubicFlatSteps(max(d1x*d1x+d1y*d1y, d2x*d2x+d2y*d2y), tol)
	if n <= 1 {
		emit(p3)
		return
	}
	if n > bezierFwdDiffMaxSteps {
		thresh := tol * (4.0 / 3.0)
		subdivideCubicExact(p0, p1, p2, p3, thresh*thresh, 0, emit)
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
		emit(Point{X: x, Y: y})
	}
	emit(p3)
}

// FlattenConic 将有理二次曲线按误差容限自适应细分为折线点流
// 入参: p0 起点, p1 控制点, p2 终点, w 权重, tol 弦高容差, emit 顶点输出回调（不含起点）
func FlattenConic(p0, p1, p2 Point, w, tol float64, emit func(Point)) {
	if tol <= 0 {
		tol = DefaultTolerance
	}
	if !(w > 0 && w-w == 0) {
		emit(p2)
		return
	}
	if math.Abs(w-1) <= 1e-9 {
		FlattenQuad(p0, p1, p2, tol, emit)
		return
	}
	flattenConicRec(p0, p1, p2, w, tol, 0, emit)
}

// ConicToCubics 将有理二次曲线转换为误差受控的三次贝塞尔段列表
// 入参: p0 起点, p1 控制点, p2 终点, w 权重, tol 容差, emit 三次段输出回调(c1,c2,end)
func ConicToCubics(p0, p1, p2 Point, w, tol float64, emit func(Point, Point, Point)) {
	if tol <= 0 {
		tol = DefaultTolerance
	}
	if !(w > 0 && w-w == 0) {
		emit(p0, p2, p2)
		return
	}
	conicToCubicsRec(p0, p1, p2, w, tol, 0, emit)
}

// ArcToConics 将端点参数化椭圆弧精确分解为最多4段有理二次弧（每段<=90度）
// 入参: start 起点, rx X半径, ry Y半径, xAxisRotDeg 旋转角度（度）, largeArc 大弧标志, sweep 顺时针标志, end 终点, emit 回调(ctrl,end,weight)
// 返回: bool 是否产出弧段（退化为直线时返回false）
func ArcToConics(start Point, rx, ry, xAxisRotDeg float64, largeArc, sweep bool, end Point, emit func(Point, Point, float64)) bool {
	if !start.Finite() || !end.Finite() || xAxisRotDeg-xAxisRotDeg != 0 || rx-rx != 0 || ry-ry != 0 {
		return false
	}
	dist := start.Dist(end)
	if !(dist > DefaultEpsilon && dist-dist == 0) {
		return false
	}
	rx, ry = math.Abs(rx), math.Abs(ry)
	if !(rx > DefaultEpsilon && ry > DefaultEpsilon) {
		return false
	}
	phi := xAxisRotDeg * math.Pi / 180.0
	sinPhi, cosPhi := math.Sincos(phi)
	dx2 := 0.5 * (start.X - end.X)
	dy2 := 0.5 * (start.Y - end.Y)
	x1p := cosPhi*dx2 + sinPhi*dy2
	y1p := -sinPhi*dx2 + cosPhi*dy2
	rxSq, rySq := rx*rx, ry*ry
	x1pSq, y1pSq := x1p*x1p, y1p*y1p
	lambda := x1pSq/rxSq + y1pSq/rySq
	if lambda > 1 {
		s := math.Sqrt(lambda)
		rx *= s
		ry *= s
		rxSq, rySq = rx*rx, ry*ry
	}
	num := max(rxSq*rySq-rxSq*y1pSq-rySq*x1pSq, 0)
	den := rxSq*y1pSq + rySq*x1pSq
	coef := 0.0
	if den > 1e-18 {
		coef = math.Sqrt(num / den)
	}
	if largeArc == sweep {
		coef = -coef
	}
	cxp := coef * (rx * y1p / ry)
	cyp := coef * (-ry * x1p / rx)
	cx := cosPhi*cxp - sinPhi*cyp + 0.5*(start.X+end.X)
	cy := sinPhi*cxp + cosPhi*cyp + 0.5*(start.Y+end.Y)
	ux, uy := (x1p-cxp)/rx, (y1p-cyp)/ry
	vx, vy := (-x1p-cxp)/rx, (-y1p-cyp)/ry
	theta1 := vectorAngle(1, 0, ux, uy)
	dTheta := vectorAngle(ux, uy, vx, vy)
	if !sweep && dTheta > 0 {
		dTheta -= 2 * math.Pi
	} else if sweep && dTheta < 0 {
		dTheta += 2 * math.Pi
	}
	segs := max(int(math.Ceil(math.Abs(dTheta)/(0.5*math.Pi))), 1)
	step := dTheta / float64(segs)
	halfStep := 0.5 * step
	w := math.Cos(halfStep)
	if cx-cx != 0 || cy-cy != 0 || w-w != 0 || math.Abs(w) <= 1e-18 {
		return false
	}
	invCos := 1.0 / w
	for i := range segs {
		a0 := theta1 + float64(i)*step
		a1 := a0 + step
		am := a0 + halfStep
		p1 := ellipsePoint(cx, cy, rx, ry, cosPhi, sinPhi, am, invCos)
		p2 := end
		if i < segs-1 {
			p2 = ellipsePoint(cx, cy, rx, ry, cosPhi, sinPhi, a1, 1)
		}
		emit(p1, p2, w)
	}
	return true
}

// quadFlatSteps 以零Sqrt四次方精确阈值二分计算二次贝塞尔细分步数（与Ceil(Sqrt(0.25*Sqrt(dSq)/tol))恒等）
// 入参: dSq 二阶差分向量模平方, tol 弦高容差
// 返回: int 细分步数[1..2048]
func quadFlatSteps(dSq, tol float64) int {
	thresh := 4 * tol
	base := thresh * thresh
	if dSq <= base {
		return 1
	}
	if dSq <= base*256 {
		if dSq <= base*16 {
			return 2
		}
		if dSq <= base*81 {
			return 3
		}
		return 4
	}
	if dSq <= base*4096 {
		if dSq <= base*1296 {
			if dSq <= base*625 {
				return 5
			}
			return 6
		}
		if dSq <= base*2401 {
			return 7
		}
		return 8
	}
	v := math.Ceil(math.Sqrt(0.25 * math.Sqrt(dSq) / tol))
	if !(v >= 1) {
		return 1
	}
	if v >= float64(math.MaxInt32) {
		return math.MaxInt32
	}
	return int(v)
}

// cubicFlatSteps 以零Sqrt四次方精确阈值二分计算三次贝塞尔细分步数（无人工硬步数上限）
// 入参: dSq 最大二阶差分向量模平方, tol 弦高容差
// 返回: int 精确细分步数
func cubicFlatSteps(dSq, tol float64) int {
	thresh := tol * (4.0 / 3.0)
	base := thresh * thresh
	if dSq <= base {
		return 1
	}
	if dSq <= base*256 {
		if dSq <= base*16 {
			return 2
		}
		if dSq <= base*81 {
			return 3
		}
		return 4
	}
	if dSq <= base*4096 {
		if dSq <= base*1296 {
			if dSq <= base*625 {
				return 5
			}
			return 6
		}
		if dSq <= base*2401 {
			return 7
		}
		return 8
	}
	v := math.Ceil(math.Sqrt(0.75 * math.Sqrt(dSq) / tol))
	if !(v >= 1) {
		return 1
	}
	if v >= float64(math.MaxInt32) {
		return math.MaxInt32
	}
	return int(v)
}

// subdivideQuadExact 对超过前向差分步数阈值的二次贝塞尔执行de Casteljau自适应精确细分直至满足容差或浮点不可再分
// 入参: p0 起点, p1 控制点, p2 终点, dSqThresh (4*tol)^2容差阈值, depth 递归深度, emit 顶点回调
func subdivideQuadExact(p0, p1, p2 Point, dSqThresh float64, depth int, emit func(Point)) {
	ax := p0.X - 2*p1.X + p2.X
	ay := p0.Y - 2*p1.Y + p2.Y
	if ax*ax+ay*ay <= dSqThresh || depth >= curveMaxSubdivDepth {
		emit(p2)
		return
	}
	q0 := Point{X: 0.5 * (p0.X + p1.X), Y: 0.5 * (p0.Y + p1.Y)}
	q1 := Point{X: 0.5 * (p1.X + p2.X), Y: 0.5 * (p1.Y + p2.Y)}
	mid := Point{X: 0.5 * (q0.X + q1.X), Y: 0.5 * (q0.Y + q1.Y)}
	if !mid.Finite() || mid == p0 || mid == p2 {
		emit(p2)
		return
	}
	subdivideQuadExact(p0, q0, mid, dSqThresh, depth+1, emit)
	subdivideQuadExact(mid, q1, p2, dSqThresh, depth+1, emit)
}

// subdivideCubicExact 对超过前向差分步数阈值的三次贝塞尔执行de Casteljau自适应精确细分直至满足容差或浮点不可再分
// 入参: p0 起点, p1 控制点1, p2 控制点2, p3 终点, dSqThresh (4/3*tol)^2容差阈值, depth 递归深度, emit 顶点回调
func subdivideCubicExact(p0, p1, p2, p3 Point, dSqThresh float64, depth int, emit func(Point)) {
	d1x := p0.X - 2*p1.X + p2.X
	d1y := p0.Y - 2*p1.Y + p2.Y
	d2x := p1.X - 2*p2.X + p3.X
	d2y := p1.Y - 2*p2.Y + p3.Y
	if max(d1x*d1x+d1y*d1y, d2x*d2x+d2y*d2y) <= dSqThresh || depth >= curveMaxSubdivDepth {
		emit(p3)
		return
	}
	p01 := Point{X: 0.5 * (p0.X + p1.X), Y: 0.5 * (p0.Y + p1.Y)}
	p12 := Point{X: 0.5 * (p1.X + p2.X), Y: 0.5 * (p1.Y + p2.Y)}
	p23 := Point{X: 0.5 * (p2.X + p3.X), Y: 0.5 * (p2.Y + p3.Y)}
	p012 := Point{X: 0.5 * (p01.X + p12.X), Y: 0.5 * (p01.Y + p12.Y)}
	p123 := Point{X: 0.5 * (p12.X + p23.X), Y: 0.5 * (p12.Y + p23.Y)}
	mid := Point{X: 0.5 * (p012.X + p123.X), Y: 0.5 * (p012.Y + p123.Y)}
	if !mid.Finite() || mid == p0 || mid == p3 {
		emit(p3)
		return
	}
	subdivideCubicExact(p0, p01, p012, mid, dSqThresh, depth+1, emit)
	subdivideCubicExact(mid, p123, p23, p3, dSqThresh, depth+1, emit)
}

// appendFlatQuad 无闭包将二次贝塞尔前向差分或精确细分顶点追加至目标切片
// 入参: out 目标顶点切片, p0 起点, p1 控制点, p2 终点, tol 弦高容差
// 返回: []Point 追加后的顶点切片
func appendFlatQuad(out []Point, p0, p1, p2 Point, tol float64) []Point {
	ax := p0.X - 2*p1.X + p2.X
	ay := p0.Y - 2*p1.Y + p2.Y
	n := quadFlatSteps(ax*ax+ay*ay, tol)
	if n <= 1 {
		return append(out, p2)
	}
	if n > bezierFwdDiffMaxSteps {
		subdivideQuadExact(p0, p1, p2, tol*tol*16, 0, func(pt Point) {
			out = append(out, pt)
		})
		return out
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
		out = append(out, Point{X: x, Y: y})
	}
	return append(out, p2)
}

// appendFlatCubic 无闭包将三次贝塞尔前向差分细分顶点追加至目标切片
// 入参: out 目标顶点切片, p0 起点, p1 控制点1, p2 控制点2, p3 终点, tol 弦高容差
// 返回: []Point 追加后的顶点切片
func appendFlatCubic(out []Point, p0, p1, p2, p3 Point, tol float64) []Point {
	d1x := p0.X - 2*p1.X + p2.X
	d1y := p0.Y - 2*p1.Y + p2.Y
	d2x := p1.X - 2*p2.X + p3.X
	d2y := p1.Y - 2*p2.Y + p3.Y
	n := cubicFlatSteps(max(d1x*d1x+d1y*d1y, d2x*d2x+d2y*d2y), tol)
	if n <= 1 {
		return append(out, p3)
	}
	if n > bezierFwdDiffMaxSteps {
		thresh := tol * (4.0 / 3.0)
		subdivideCubicExact(p0, p1, p2, p3, thresh*thresh, 0, func(pt Point) {
			out = append(out, pt)
		})
		return out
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
		out = append(out, Point{X: x, Y: y})
	}
	return append(out, p3)
}

// flattenConicRec 平坦化有理二次曲线，常规权重走前向差分快路径，极端权重递归细分直至满足容差
// 入参: p0 起点, p1 控制点, p2 终点, w 权重, tol 容差, depth 当前深度, emit 回调
func flattenConicRec(p0, p1, p2 Point, w, tol float64, depth int, emit func(Point)) {
	mid := EvalConic(p0, p1, p2, w, 0.5)
	dx := mid.X - 0.5*(p0.X+p2.X)
	dy := mid.Y - 0.5*(p0.Y+p2.Y)
	d2 := dx*dx + dy*dy
	if !mid.Finite() || mid == p0 || mid == p2 || d2 <= tol*tol || depth >= curveMaxSubdivDepth {
		emit(p2)
		return
	}
	if depth == 0 && w >= 0.5 && w <= 2.0 {
		scale := max(w, 1.0/w)
		steps := int(math.Ceil(math.Sqrt(scale * math.Sqrt(d2) / tol)))
		if steps >= 2 && steps <= 256 {
			dt := 1.0 / float64(steps)
			ax := p0.X - 2*w*p1.X + p2.X
			ay := p0.Y - 2*w*p1.Y + p2.Y
			bx := 2 * (w*p1.X - p0.X)
			by := 2 * (w*p1.Y - p0.Y)
			ad := 2 * (1 - w)
			bd := 2 * (w - 1)
			nx, ny, dn := p0.X, p0.Y, 1.0
			dt2 := dt * dt
			dnx := bx*dt + ax*dt2
			dny := by*dt + ay*dt2
			ddnx := 2 * ax * dt2
			ddny := 2 * ay * dt2
			ddn := bd*dt + ad*dt2
			dddn := 2 * ad * dt2
			for i := 1; i < steps; i++ {
				nx += dnx
				ny += dny
				dn += ddn
				dnx += ddnx
				dny += ddny
				ddn += dddn
				inv := 1.0 / dn
				emit(Point{X: nx * inv, Y: ny * inv})
			}
			emit(p2)
			return
		}
	}
	wNext := math.Sqrt(0.5 * (1 + w))
	inv := 1.0 / (1 + w)
	c1 := Point{X: (p0.X + w*p1.X) * inv, Y: (p0.Y + w*p1.Y) * inv}
	c2 := Point{X: (w*p1.X + p2.X) * inv, Y: (w*p1.Y + p2.Y) * inv}
	flattenConicRec(p0, c1, mid, wNext, tol, depth+1, emit)
	flattenConicRec(mid, c2, p2, wNext, tol, depth+1, emit)
}

// conicToCubicsRec 递归转换有理二次曲线为高精度三次贝塞尔段
// 入参: p0 起点, p1 控制点, p2 终点, w 权重, tol 容差, depth 深度, emit 回调
func conicToCubicsRec(p0, p1, p2 Point, w, tol float64, depth int, emit func(Point, Point, Point)) {
	k := 4.0 * w / (3.0 * (1.0 + w))
	c1 := p0.Lerp(p1, k)
	c2 := p2.Lerp(p1, k)
	mid := EvalConic(p0, p1, p2, w, 0.5)
	if !mid.Finite() || mid == p0 || mid == p2 || depth >= curveMaxSubdivDepth {
		emit(c1, c2, p2)
		return
	}
	err25 := EvalConic(p0, p1, p2, w, 0.25).Dist(EvalCubic(p0, c1, c2, p2, 0.25))
	err75 := EvalConic(p0, p1, p2, w, 0.75).Dist(EvalCubic(p0, c1, c2, p2, 0.75))
	if max(err25, err75) <= tol {
		emit(c1, c2, p2)
		return
	}
	wNext := math.Sqrt(0.5 * (1 + w))
	inv := 1.0 / (1 + w)
	q1 := Point{X: (p0.X + w*p1.X) * inv, Y: (p0.Y + w*p1.Y) * inv}
	q2 := Point{X: (w*p1.X + p2.X) * inv, Y: (w*p1.Y + p2.Y) * inv}
	conicToCubicsRec(p0, q1, mid, wNext, tol, depth+1, emit)
	conicToCubicsRec(mid, q2, p2, wNext, tol, depth+1, emit)
}

// ellipsePoint 按参数角与径向倍率计算旋转椭圆上的点或切线交点
// 入参: cx 圆心X, cy 圆心Y, rx X半径, ry Y半径, cosPhi 旋转余弦, sinPhi 旋转正弦, angle 角度, radialScale 径向倍率
// 返回: Point 坐标点
func ellipsePoint(cx, cy, rx, ry, cosPhi, sinPhi, angle, radialScale float64) Point {
	s, c := math.Sincos(angle)
	ex, ey := rx*c*radialScale, ry*s*radialScale
	return Point{X: cx + cosPhi*ex - sinPhi*ey, Y: cy + sinPhi*ex + cosPhi*ey}
}

// vectorAngle 计算两二维向量之间的有向夹角（弧度）
// 入参: ux 向量1X, uy 向量1Y, vx 向量2X, vy 向量2Y
// 返回: float64 有向夹角弧度
func vectorAngle(ux, uy, vx, vy float64) float64 {
	dot := ux*vx + uy*vy
	cross := ux*vy - uy*vx
	return math.Atan2(cross, dot)
}

// cubicExtrema 求解一维三次贝塞尔导数在开区间(0,1)内的极值点参数
// 入参: v0 起点值, v1 控制点1值, v2 控制点2值, v3 终点值
// 返回: [2]float64 极值参数数组, int 有效极值个数
func cubicExtrema(v0, v1, v2, v3 float64) ([2]float64, int) {
	a := -v0 + 3*v1 - 3*v2 + v3
	b := 2 * (v0 - 2*v1 + v2)
	c := v1 - v0
	var roots [2]float64
	n := 0
	if math.Abs(a) <= 1e-15 {
		if math.Abs(b) > 1e-15 {
			if t := -c / b; t > 0 && t < 1 {
				roots[n] = t
				n++
			}
		}
		return roots, n
	}
	disc := b*b - 4*a*c
	if disc < 0 {
		return roots, 0
	}
	sq := math.Sqrt(disc)
	if t := (-b - sq) / (2 * a); t > 0 && t < 1 {
		roots[n] = t
		n++
	}
	if t := (-b + sq) / (2 * a); t > 0 && t < 1 {
		roots[n] = t
		n++
	}
	return roots, n
}

// conicExtrema 求解一维有理二次贝塞尔导数在开区间(0,1)内的极值点参数
// 入参: x0 起点值, x1 控制点值, x2 终点值, w 权重
// 返回: [2]float64 极值参数数组, int 有效极值个数
func conicExtrema(x0, x1, x2, w float64) ([2]float64, int) {
	c0 := w * (x1 - x0)
	c1 := x2 - x0
	c2 := w * (x2 - x1)
	pa := c0 - c1 + c2
	pb := c1 - 2*c0
	pc := c0
	var roots [2]float64
	n := 0
	if math.Abs(pa) <= 1e-15 {
		if math.Abs(pb) > 1e-15 {
			if t := -pc / pb; t > 0 && t < 1 {
				roots[n] = t
				n++
			}
		}
		return roots, n
	}
	disc := pb*pb - 4*pa*pc
	if disc < 0 {
		return roots, 0
	}
	sq := math.Sqrt(disc)
	if t := (-pb - sq) / (2 * pa); t > 0 && t < 1 {
		roots[n] = t
		n++
	}
	if t := (-pb + sq) / (2 * pa); t > 0 && t < 1 {
		roots[n] = t
		n++
	}
	return roots, n
}
