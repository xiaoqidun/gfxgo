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

package svg

import (
	"bytes"
	"math"
	"strconv"

	"github.com/xiaoqidun/gfxgo"
)

// pathCursor 跟踪紧凑相对路径序列化的定点坐标状态
type pathCursor struct {
	hasPath bool
	curX    int64
	curY    int64
	startX  int64
	startY  int64
	lastCmd byte
}

// fixedBox 表示定点量化后的整数包围盒
type fixedBox struct {
	minX, minY int64
	maxX, maxY int64
}

// quantScale 返回定点量化缩放倍率，精度超过6位时返回0表示回退浮点编码
// 入参: prec 小数精度位数
// 返回: int64 缩放倍率
func quantScale(prec int) int64 {
	switch prec {
	case 1:
		return 10
	case 2:
		return 100
	case 3:
		return 1000
	case 4:
		return 10000
	case 5:
		return 100000
	case 6:
		return 1000000
	default:
		return 0
	}
}

// quantizeXY 将浮点坐标按定点倍率四舍五入为安全整数坐标
// 入参: x 横坐标, y 纵坐标, fscale 浮点缩放倍率
// 返回: int64 量化X, int64 量化Y, bool 是否在安全范围内
func quantizeXY(x, y, fscale float64) (int64, int64, bool) {
	sx, sy := x*fscale, y*fscale
	if math.IsNaN(sx) || math.IsInf(sx, 0) || math.IsNaN(sy) || math.IsInf(sy, 0) {
		return 0, 0, false
	}
	if math.Abs(sx) > 1e15 || math.Abs(sy) > 1e15 {
		return 0, 0, false
	}
	return int64(math.Round(sx)), int64(math.Round(sy)), true
}

// inspectCompactPath 校验路径能否安全定点量化并计算量化包围盒与指令数
// 入参: path 仅含直线与标准贝塞尔的路径, fscale 浮点缩放倍率
// 返回: fixedBox 量化包围盒, int 指令数, bool 是否支持紧凑编码
func inspectCompactPath(path gfxgo.Path, fscale float64) (fixedBox, int, bool) {
	var box fixedBox
	hasPt := false
	ops := 0
	include := func(pt gfxgo.Point) bool {
		qx, qy, ok := quantizeXY(pt.X, pt.Y, fscale)
		if !ok {
			return false
		}
		if !hasPt {
			box = fixedBox{minX: qx, minY: qy, maxX: qx, maxY: qy}
			hasPt = true
		} else {
			box.minX = min(box.minX, qx)
			box.minY = min(box.minY, qy)
			box.maxX = max(box.maxX, qx)
			box.maxY = max(box.maxY, qy)
		}
		return true
	}
	for seg := range path.Segments() {
		switch seg.Verb {
		case gfxgo.VerbMove, gfxgo.VerbLine:
			if !include(seg.P0) {
				return fixedBox{}, 0, false
			}
			ops++
		case gfxgo.VerbQuad:
			if !include(seg.P0) || !include(seg.P1) {
				return fixedBox{}, 0, false
			}
			ops++
		case gfxgo.VerbCubic:
			if !include(seg.P0) || !include(seg.P1) || !include(seg.P2) {
				return fixedBox{}, 0, false
			}
			ops++
		case gfxgo.VerbClose:
			ops++
		default:
			return fixedBox{}, 0, false
		}
	}
	return box, ops, hasPt
}

// appendFixedCoord 将定点整数格式化为去尾零与前导零的紧凑SVG数字
// 入参: buf 输出缓冲, q 定点整数, prec 小数位数, scale 缩放倍率, needSep 非负数前是否需分隔空格
// 返回: []byte 追加后的切片
func appendFixedCoord(buf []byte, q int64, prec int, scale int64, needSep bool) []byte {
	var u uint64
	if q < 0 {
		buf = append(buf, '-')
		u = uint64(-q)
	} else {
		if needSep {
			buf = append(buf, ' ')
		}
		u = uint64(q)
	}
	div := uint64(scale)
	intPart := u / div
	fracPart := u % div
	if fracPart == 0 {
		return strconv.AppendUint(buf, intPart, 10)
	}
	if intPart > 0 {
		buf = strconv.AppendUint(buf, intPart, 10)
	}
	buf = append(buf, '.')
	digits := prec
	for fracPart%10 == 0 {
		fracPart /= 10
		digits--
	}
	var tmp [8]byte
	pos := len(tmp)
	for range digits {
		pos--
		tmp[pos] = byte('0' + fracPart%10)
		fracPart /= 10
	}
	return append(buf, tmp[pos:]...)
}

// appendCompactPath 将路径按定点相对命令（M/m/h/v/l/q/c/z）追加到目标缓冲，零长子路径输出h0保留退化描边线帽
// 入参: buf 输出缓冲, path 仅含直线与标准贝塞尔的路径, prec 小数位数, scale 定点倍率, cur 坐标游标
// 返回: []byte 追加后的切片
func appendCompactPath(buf []byte, path gfxgo.Path, prec int, scale int64, cur *pathCursor) []byte {
	fscale := float64(scale)
	subHasDraw := false
	subHasZeroLine := false
	for seg := range path.Segments() {
		switch seg.Verb {
		case gfxgo.VerbMove:
			if !subHasDraw && subHasZeroLine {
				buf = append(buf, 'h', '0')
				cur.lastCmd = 'h'
			}
			qx, qy, _ := quantizeXY(seg.P0.X, seg.P0.Y, fscale)
			if !cur.hasPath {
				buf = append(buf, 'M')
				buf = appendFixedCoord(buf, qx, prec, scale, false)
				buf = appendFixedCoord(buf, qy, prec, scale, true)
				cur.hasPath = true
			} else {
				buf = append(buf, 'm')
				buf = appendFixedCoord(buf, qx-cur.curX, prec, scale, false)
				buf = appendFixedCoord(buf, qy-cur.curY, prec, scale, true)
			}
			cur.curX, cur.curY = qx, qy
			cur.startX, cur.startY = qx, qy
			cur.lastCmd = 0
			subHasDraw = false
			subHasZeroLine = false
		case gfxgo.VerbLine:
			qx, qy, _ := quantizeXY(seg.P0.X, seg.P0.Y, fscale)
			dx, dy := qx-cur.curX, qy-cur.curY
			if dx != 0 || dy != 0 {
				subHasDraw = true
				if dy == 0 {
					if cur.lastCmd != 'h' {
						buf = append(buf, 'h')
						buf = appendFixedCoord(buf, dx, prec, scale, false)
						cur.lastCmd = 'h'
					} else {
						buf = appendFixedCoord(buf, dx, prec, scale, true)
					}
					cur.curX = qx
				} else if dx == 0 {
					if cur.lastCmd != 'v' {
						buf = append(buf, 'v')
						buf = appendFixedCoord(buf, dy, prec, scale, false)
						cur.lastCmd = 'v'
					} else {
						buf = appendFixedCoord(buf, dy, prec, scale, true)
					}
					cur.curY = qy
				} else {
					if cur.lastCmd != 'l' {
						buf = append(buf, 'l')
						buf = appendFixedCoord(buf, dx, prec, scale, false)
						cur.lastCmd = 'l'
					} else {
						buf = appendFixedCoord(buf, dx, prec, scale, true)
					}
					buf = appendFixedCoord(buf, dy, prec, scale, true)
					cur.curX, cur.curY = qx, qy
				}
			} else {
				subHasZeroLine = true
			}
		case gfxgo.VerbQuad:
			subHasDraw = true
			qcx, qcy, _ := quantizeXY(seg.P0.X, seg.P0.Y, fscale)
			qx, qy, _ := quantizeXY(seg.P1.X, seg.P1.Y, fscale)
			if cur.lastCmd != 'q' {
				buf = append(buf, 'q')
				buf = appendFixedCoord(buf, qcx-cur.curX, prec, scale, false)
				cur.lastCmd = 'q'
			} else {
				buf = appendFixedCoord(buf, qcx-cur.curX, prec, scale, true)
			}
			buf = appendFixedCoord(buf, qcy-cur.curY, prec, scale, true)
			buf = appendFixedCoord(buf, qx-cur.curX, prec, scale, true)
			buf = appendFixedCoord(buf, qy-cur.curY, prec, scale, true)
			cur.curX, cur.curY = qx, qy
		case gfxgo.VerbCubic:
			subHasDraw = true
			qc1x, qc1y, _ := quantizeXY(seg.P0.X, seg.P0.Y, fscale)
			qc2x, qc2y, _ := quantizeXY(seg.P1.X, seg.P1.Y, fscale)
			qx, qy, _ := quantizeXY(seg.P2.X, seg.P2.Y, fscale)
			if cur.lastCmd != 'c' {
				buf = append(buf, 'c')
				buf = appendFixedCoord(buf, qc1x-cur.curX, prec, scale, false)
				cur.lastCmd = 'c'
			} else {
				buf = appendFixedCoord(buf, qc1x-cur.curX, prec, scale, true)
			}
			buf = appendFixedCoord(buf, qc1y-cur.curY, prec, scale, true)
			buf = appendFixedCoord(buf, qc2x-cur.curX, prec, scale, true)
			buf = appendFixedCoord(buf, qc2y-cur.curY, prec, scale, true)
			buf = appendFixedCoord(buf, qx-cur.curX, prec, scale, true)
			buf = appendFixedCoord(buf, qy-cur.curY, prec, scale, true)
			cur.curX, cur.curY = qx, qy
		case gfxgo.VerbClose:
			subHasDraw = true
			buf = append(buf, 'z')
			cur.curX, cur.curY = cur.startX, cur.startY
			cur.lastCmd = 'z'
		}
	}
	if !subHasDraw && subHasZeroLine {
		buf = append(buf, 'h', '0')
		cur.lastCmd = 'h'
	}
	return buf
}

// encodePathBytes 将gfxgo.Path编码为高精度紧凑SVG相对路径字节切片并复用编码器缓冲，超量程自动回退浮点编码
// 入参: path 源路径
// 返回: []byte 紧凑SVG d字节切片
func (e *encoder) encodePathBytes(path gfxgo.Path) []byte {
	return e.encodePathBytesPrec(path, e.prec)
}

// encodePathBytesPrec 按指定小数精度将gfxgo.Path编码为紧凑SVG相对路径字节切片并复用编码器缓冲
// 入参: path 源路径, prec 小数精度位数
// 返回: []byte 紧凑SVG d字节切片
func (e *encoder) encodePathBytesPrec(path gfxgo.Path, prec int) []byte {
	if path.Empty() {
		return nil
	}
	if prec <= 0 {
		prec = 3
	}
	curves := path.ToCurves(math.Pow(10, -float64(prec)) * 0.5)
	if scale := quantScale(prec); scale > 0 {
		if _, _, ok := inspectCompactPath(curves, float64(scale)); ok {
			var cur pathCursor
			e.pathBuf = appendCompactPath(e.pathBuf[:0], curves, prec, scale, &cur)
			return e.pathBuf
		}
	}
	e.pathBuf = append(e.pathBuf[:0], curves.ToSVG(prec)...)
	return e.pathBuf
}

// writeTransformAttr 在矩阵非单位矩阵时向目标缓冲写出SVG transform属性
// 入参: buf 目标缓冲, m 变换矩阵
func (e *encoder) writeTransformAttr(buf *bytes.Buffer, m gfxgo.Matrix) {
	if m.IsZero() || m.IsIdentity() {
		return
	}
	buf.WriteString(` transform="`)
	e.writeMatrixValue(buf, m)
	buf.WriteByte('"')
}

// writeMatrixValue 按SVG matrix(a b c d e f)或简洁translate格式写出仿射变换，线性分量保留高有效位精度
// 入参: buf 目标缓冲, m 变换矩阵
func (e *encoder) writeMatrixValue(buf *bytes.Buffer, m gfxgo.Matrix) {
	p := m.AffineParams()
	if math.Abs(p[0]-1) < 1e-9 && math.Abs(p[1]) < 1e-9 && math.Abs(p[2]) < 1e-9 && math.Abs(p[3]-1) < 1e-9 {
		buf.WriteString(`translate(`)
		e.writeNum(buf, p[4])
		if math.Abs(p[5]) >= 1e-9 {
			buf.WriteByte(' ')
			e.writeNum(buf, p[5])
		}
		buf.WriteByte(')')
		return
	}
	buf.WriteString(`matrix(`)
	for i, v := range p {
		if i > 0 {
			buf.WriteByte(' ')
		}
		if i < 4 {
			e.writeMatrixCoeff(buf, v)
		} else {
			e.writeNum(buf, v)
		}
	}
	buf.WriteByte(')')
}
