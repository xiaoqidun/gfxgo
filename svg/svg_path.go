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

package svg

import (
	"bytes"
	"math"

	"github.com/xiaoqidun/gfxgo"
)

// encodePathData 将gfxgo.Path编码为高精度紧凑SVG路径数据（自动转换Conic为三次贝塞尔）
// 入参: path 源路径
// 返回: string 紧凑SVG d字符串
func (e *encoder) encodePathData(path gfxgo.Path) string {
	return path.ToSVG(e.prec)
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

// writeMatrixValue 按SVG matrix(a b c d e f)或简洁translate格式写出仿射变换
// 入参: buf 目标缓冲, m 变换矩阵
func (e *encoder) writeMatrixValue(buf *bytes.Buffer, m gfxgo.Matrix) {
	p := m.AffineParams()
	if math.Abs(p[0]-1) < 1e-9 && math.Abs(p[1]) < 1e-9 && math.Abs(p[2]) < 1e-9 && math.Abs(p[3]-1) < 1e-9 {
		buf.WriteString(`translate(`)
		buf.WriteString(e.fmtNum(p[4]))
		if math.Abs(p[5]) >= 1e-9 {
			buf.WriteByte(' ')
			buf.WriteString(e.fmtNum(p[5]))
		}
		buf.WriteByte(')')
		return
	}
	buf.WriteString(`matrix(`)
	for i, v := range p {
		if i > 0 {
			buf.WriteByte(' ')
		}
		buf.WriteString(e.fmtNum(v))
	}
	buf.WriteByte(')')
}
