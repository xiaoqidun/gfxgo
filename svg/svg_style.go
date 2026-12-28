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
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/xiaoqidun/gfxgo"
)

// cssSimpleSelector 表示单个复合简单CSS选择器（标签、ID与类集合）
type cssSimpleSelector struct {
	tag     string
	id      string
	classes []string
}

// cssSelector 表示支持后代组合的CSS选择器链及其权重特异性
type cssSelector struct {
	parts []cssSimpleSelector
	spec  int
}

// cssRule 表示解析后的单条CSS样式规则（含常规与!important声明）
type cssRule struct {
	selectors []cssSelector
	decls     map[string]string
	important map[string]string
	order     int
}

// transformToken 表示transform函数参数词法扫描出的数值与可选单位片段
type transformToken struct {
	num  string
	unit string
}

// cssIndexedSelector 保存规则索引下标与对应选择器，供分桶O(1)匹配查表
type cssIndexedSelector struct {
	ruleIdx int
	sel     cssSelector
}

// cssRuleIndex 按最右端简单选择器特征构建的只读CSS规则桶索引
type cssRuleIndex struct {
	byID      map[string][]cssIndexedSelector
	byClass   map[string][]cssIndexedSelector
	byTag     map[string][]cssIndexedSelector
	universal []cssIndexedSelector
}

// parseLengthScale 返回SVG长度单位的像素换算系数（大小写不敏感）
// 入参: unit 单位文本, ref 百分比参考尺寸, fontSize em/ex参考字号, dpi 每英寸像素数
// 返回: float64 换算系数, bool 是否为已知有效单位
func parseLengthScale(unit string, ref, fontSize, dpi float64) (float64, bool) {
	if unit == "" {
		return 1.0, true
	}
	if dpi <= 0 {
		dpi = 96
	}
	if fontSize <= 0 {
		fontSize = 16
	}
	if unit == "%" {
		return ref / 100.0, true
	}
	if len(unit) != 2 {
		return 0, false
	}
	u0, u1 := unit[0], unit[1]
	if u0 >= 'A' && u0 <= 'Z' {
		u0 += 'a' - 'A'
	}
	if u1 >= 'A' && u1 <= 'Z' {
		u1 += 'a' - 'A'
	}
	switch [2]byte{u0, u1} {
	case [2]byte{'p', 'x'}:
		return 1.0, true
	case [2]byte{'p', 't'}:
		return dpi / 72.0, true
	case [2]byte{'p', 'c'}:
		return dpi / 6.0, true
	case [2]byte{'i', 'n'}:
		return dpi, true
	case [2]byte{'c', 'm'}:
		return dpi / 2.54, true
	case [2]byte{'m', 'm'}:
		return dpi / 25.4, true
	case [2]byte{'e', 'm'}:
		return fontSize, true
	case [2]byte{'e', 'x'}:
		return fontSize * 0.5, true
	default:
		return 0, false
	}
}

// parseLength 解析带SVG物理或相对单位的长度数值并转换为逻辑像素（单位大小写不敏感）
// 入参: raw 长度文本, ref 百分比参考尺寸, fontSize em/ex字号参考值, dpi 每英寸像素数
// 返回: float64 换算后长度, bool 是否解析成功
func parseLength(raw string, ref, fontSize, dpi float64) (float64, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 0, false
	}
	last := s[len(s)-1]
	if last >= '0' && last <= '9' {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, false
		}
		return v, true
	}
	scale := 1.0
	if last == '%' {
		scale, _ = parseLengthScale("%", ref, fontSize, dpi)
		s = s[:len(s)-1]
	} else if len(s) >= 2 {
		if sc, ok := parseLengthScale(s[len(s)-2:], ref, fontSize, dpi); ok {
			scale = sc
			s = s[:len(s)-2]
		}
	}
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return v * scale, true
}

// parseOpacity 解析透明度数值（支持浮点与百分比）并钳位至[0,1]
// 入参: raw 透明度文本
// 返回: float32 归一化透明度, bool 是否解析成功
func parseOpacity(raw string) (float32, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 1, false
	}
	div := 1.0
	if strings.HasSuffix(s, "%") {
		s = strings.TrimSuffix(s, "%")
		div = 100.0
	}
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 1, false
	}
	return float32(min(max(v/div, 0), 1)), true
}

// parseNumberList 按SVG词法扫描浮点数列表（兼容空格、逗号与紧邻负号/小数点）
// 入参: raw 数值串
// 返回: []float64 解析得到的浮点数切片
func parseNumberList(raw string) []float64 {
	return parseNumbersInto(nil, raw)
}

// parseNumbersInto 按SVG词法扫描浮点数列表并追加写入目标缓冲，供固定参数场景零分配复用
// 入参: dst 目标缓冲切片, raw 数值串
// 返回: []float64 追加后的浮点数切片
func parseNumbersInto(dst []float64, raw string) []float64 {
	out := dst
	n := len(raw)
	i := 0
	for i < n {
		for i < n && (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\n' || raw[i] == '\r' || raw[i] == ',') {
			i++
		}
		if i >= n {
			break
		}
		start := i
		if raw[i] == '+' || raw[i] == '-' {
			i++
		}
		digits := false
		for i < n && raw[i] >= '0' && raw[i] <= '9' {
			i++
			digits = true
		}
		if i < n && raw[i] == '.' {
			i++
			for i < n && raw[i] >= '0' && raw[i] <= '9' {
				i++
				digits = true
			}
		}
		if !digits {
			i++
			continue
		}
		if i < n && (raw[i] == 'e' || raw[i] == 'E') {
			expPos := i
			i++
			if i < n && (raw[i] == '+' || raw[i] == '-') {
				i++
			}
			expDigits := false
			for i < n && raw[i] >= '0' && raw[i] <= '9' {
				i++
				expDigits = true
			}
			if !expDigits {
				i = expPos
			}
		}
		if v, err := strconv.ParseFloat(raw[start:i], 64); err == nil && v-v == 0 {
			out = append(out, v)
		}
	}
	return out
}

// parseViewBox 解析SVG viewBox四元组(minX minY width height)
// 入参: raw viewBox属性文本
// 返回: gfxgo.Rect 视口矩形, bool 是否合法有效
func parseViewBox(raw string) (gfxgo.Rect, bool) {
	var buf [4]float64
	nums := parseNumbersInto(buf[:0], raw)
	if len(nums) != 4 || nums[2] <= 0 || nums[3] <= 0 {
		return gfxgo.Rect{}, false
	}
	return gfxgo.RectXYWH(nums[0], nums[1], nums[2], nums[3]), true
}

// computeViewBoxMatrix 按SVG viewBox与preserveAspectRatio规则计算源到目标矩形的映射矩阵
// 入参: vb 源视口矩形, dst 目标矩形, par preserveAspectRatio属性值
// 返回: gfxgo.Matrix 映射变换矩阵
func computeViewBoxMatrix(vb, dst gfxgo.Rect, par string) gfxgo.Matrix {
	if vb.Empty() || dst.Empty() {
		return gfxgo.Identity()
	}
	sx := dst.Width() / vb.Width()
	sy := dst.Height() / vb.Height()
	align := "xMidYMid"
	meetOrSlice := "meet"
	fields := strings.Fields(par)
	if len(fields) > 0 && fields[0] == "defer" {
		fields = fields[1:]
	}
	if len(fields) > 0 {
		align = fields[0]
	}
	if len(fields) > 1 {
		meetOrSlice = fields[1]
	}
	if align == "none" {
		return gfxgo.Translate(dst.Min.X, dst.Min.Y).Mul(gfxgo.Scale(sx, sy)).Mul(gfxgo.Translate(-vb.Min.X, -vb.Min.Y))
	}
	scale := min(sx, sy)
	if meetOrSlice == "slice" {
		scale = max(sx, sy)
	}
	tx := dst.Min.X - vb.Min.X*scale
	ty := dst.Min.Y - vb.Min.Y*scale
	extraX := dst.Width() - vb.Width()*scale
	extraY := dst.Height() - vb.Height()*scale
	switch {
	case strings.HasPrefix(align, "xMid"):
		tx += extraX * 0.5
	case strings.HasPrefix(align, "xMax"):
		tx += extraX
	}
	switch {
	case strings.HasSuffix(align, "YMid"):
		ty += extraY * 0.5
	case strings.HasSuffix(align, "YMax"):
		ty += extraY
	}
	return gfxgo.Translate(tx, ty).Mul(gfxgo.Scale(scale, scale))
}

// scanTransformTokens 按词法逐项扫描transform参数中的数值与可选单位，支持紧邻负号、小数点与单位后缀
// 入参: dst 目标缓冲, raw 括号内参数串
// 返回: []transformToken 词元切片, bool 是否全部合法
func scanTransformTokens(dst []transformToken, raw string) ([]transformToken, bool) {
	out := dst
	n := len(raw)
	i := 0
	for i < n {
		for i < n && (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\n' || raw[i] == '\r' || raw[i] == ',') {
			i++
		}
		if i >= n {
			break
		}
		start := i
		if raw[i] == '+' || raw[i] == '-' {
			i++
		}
		digits := false
		for i < n && raw[i] >= '0' && raw[i] <= '9' {
			i++
			digits = true
		}
		if i < n && raw[i] == '.' {
			i++
			for i < n && raw[i] >= '0' && raw[i] <= '9' {
				i++
				digits = true
			}
		}
		if !digits {
			return nil, false
		}
		if i < n && (raw[i] == 'e' || raw[i] == 'E') {
			expPos := i
			i++
			if i < n && (raw[i] == '+' || raw[i] == '-') {
				i++
			}
			expDigits := false
			for i < n && raw[i] >= '0' && raw[i] <= '9' {
				i++
				expDigits = true
			}
			if !expDigits {
				i = expPos
			}
		}
		numEnd := i
		if i < n && raw[i] == '%' {
			i++
		} else {
			for i < n && ((raw[i] >= 'a' && raw[i] <= 'z') || (raw[i] >= 'A' && raw[i] <= 'Z')) {
				i++
			}
		}
		out = append(out, transformToken{num: raw[start:numEnd], unit: raw[numEnd:i]})
	}
	return out, true
}

// parseTransformLength 解析transform长度词元并按可选单位换算为逻辑像素
// 入参: tok 参数词元
// 返回: float64 换算后长度, bool 是否合法
func parseTransformLength(tok transformToken) (float64, bool) {
	v, err := strconv.ParseFloat(tok.num, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	scale, ok := parseLengthScale(tok.unit, 0, 16, 96)
	if !ok {
		return 0, false
	}
	return v * scale, true
}

// parseTransformNumber 解析无单位transform浮点参数词元
// 入参: tok 参数词元
// 返回: float64 浮点数值, bool 是否合法
func parseTransformNumber(tok transformToken) (float64, bool) {
	if tok.unit != "" {
		return 0, false
	}
	v, err := strconv.ParseFloat(tok.num, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return v, true
}

// parseTransformAngle 解析transform角度词元并换算为弧度（默认deg，支持deg/grad/rad/turn大小写不敏感）
// 入参: tok 角度词元
// 返回: float64 弧度值, bool 是否合法
func parseTransformAngle(tok transformToken) (float64, bool) {
	v, err := strconv.ParseFloat(tok.num, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	scale := math.Pi / 180.0
	if tok.unit != "" {
		switch {
		case strings.EqualFold(tok.unit, "deg"):
		case strings.EqualFold(tok.unit, "grad"):
			scale = math.Pi / 200.0
		case strings.EqualFold(tok.unit, "rad"):
			scale = 1.0
		case strings.EqualFold(tok.unit, "turn"):
			scale = 2 * math.Pi
		default:
			return 0, false
		}
	}
	return v * scale, true
}

// parseTransform 解析SVG与CSS transform属性中的全部变换函数并按序累乘
// 入参: raw transform属性文本
// 返回: gfxgo.Matrix 组合仿射矩阵
func parseTransform(raw string) gfxgo.Matrix {
	m := gfxgo.Identity()
	s := raw
	for {
		open := strings.IndexByte(s, '(')
		if open < 0 {
			break
		}
		closeIdx := strings.IndexByte(s[open+1:], ')')
		if closeIdx < 0 {
			break
		}
		name := strings.TrimSpace(s[:open])
		if sep := strings.LastIndexAny(name, " \t\r\n,"); sep >= 0 {
			name = name[sep+1:]
		}
		argStr := s[open+1 : open+1+closeIdx]
		s = s[open+1+closeIdx+1:]
		lowerName := strings.ToLower(name)
		if lowerName == "rotate" || lowerName == "skewx" || lowerName == "skewy" {
			args := parseTransformAngleArgs(argStr)
			switch lowerName {
			case "rotate":
				if len(args) == 1 {
					m = m.Mul(gfxgo.Rotate(args[0]))
				} else if len(args) >= 3 {
					m = m.Mul(gfxgo.Translate(args[1], args[2])).Mul(gfxgo.Rotate(args[0])).Mul(gfxgo.Translate(-args[1], -args[2]))
				}
			case "skewx":
				if len(args) >= 1 {
					m = m.Mul(gfxgo.Skew(math.Tan(args[0]), 0))
				}
			case "skewy":
				if len(args) >= 1 {
					m = m.Mul(gfxgo.Skew(0, math.Tan(args[0])))
				}
			}
			continue
		}
		var tokBuf [6]transformToken
		toks, ok := scanTransformTokens(tokBuf[:0], argStr)
		if !ok || len(toks) == 0 {
			continue
		}
		var argBuf [6]float64
		args := argBuf[:0]
		isTranslate := lowerName == "translate" || lowerName == "translatex" || lowerName == "translatey"
		valid := true
		for _, tok := range toks {
			var v float64
			var vok bool
			if isTranslate {
				v, vok = parseTransformLength(tok)
			} else {
				v, vok = parseTransformNumber(tok)
			}
			if !vok {
				valid = false
				break
			}
			args = append(args, v)
		}
		if !valid {
			continue
		}
		switch lowerName {
		case "matrix":
			if len(args) == 6 {
				m = m.Mul(gfxgo.Affine(args[0], args[1], args[2], args[3], args[4], args[5]))
			}
		case "translate":
			if len(args) == 1 {
				m = m.Mul(gfxgo.Translate(args[0], 0))
			} else if len(args) >= 2 {
				m = m.Mul(gfxgo.Translate(args[0], args[1]))
			}
		case "translatex":
			if len(args) >= 1 {
				m = m.Mul(gfxgo.Translate(args[0], 0))
			}
		case "translatey":
			if len(args) >= 1 {
				m = m.Mul(gfxgo.Translate(0, args[0]))
			}
		case "scale":
			if len(args) == 1 {
				m = m.Mul(gfxgo.Scale(args[0], args[0]))
			} else if len(args) >= 2 {
				m = m.Mul(gfxgo.Scale(args[0], args[1]))
			}
		case "scalex":
			if len(args) >= 1 {
				m = m.Mul(gfxgo.Scale(args[0], 1))
			}
		case "scaley":
			if len(args) >= 1 {
				m = m.Mul(gfxgo.Scale(1, args[0]))
			}
		}
	}
	return m
}

// parseTransformAngleArgs 按词法解析rotate/skew函数参数，首个参数支持角度单位并转为弧度，支持无空格紧邻负号与带单位坐标
// 入参: raw 括号内参数文本
// 返回: []float64 首元素为弧度的参数切片
func parseTransformAngleArgs(raw string) []float64 {
	var tokBuf [4]transformToken
	toks, ok := scanTransformTokens(tokBuf[:0], raw)
	if !ok || len(toks) == 0 {
		return nil
	}
	out := make([]float64, 0, len(toks))
	for i, tok := range toks {
		if i == 0 {
			v, vok := parseTransformAngle(tok)
			if !vok {
				return nil
			}
			out = append(out, v)
			continue
		}
		v, vok := parseTransformLength(tok)
		if !vok {
			return out
		}
		out = append(out, v)
	}
	return out
}

// stripImportantSuffix 仅检查声明值末尾是否带有!important（支持!与important间空白），避免整串ToLower分配
// 入参: v 已去首尾空白的声明值
// 返回: string 去除!important后的值, bool 是否为!important声明
func stripImportantSuffix(v string) (string, bool) {
	if len(v) < 10 || !strings.EqualFold(v[len(v)-9:], "important") {
		return v, false
	}
	j := len(v) - 9
	for j > 0 && (v[j-1] == ' ' || v[j-1] == '\t' || v[j-1] == '\n' || v[j-1] == '\r') {
		j--
	}
	if j == 0 || v[j-1] != '!' {
		return v, false
	}
	return strings.TrimSpace(v[:j-1]), true
}

// parseStyleDecls 剥离注释并以词法感知方式解析CSS声明块，分别收集普通声明与!important高优先级声明
// 入参: raw CSS声明块文本
// 返回: map[string]string 普通声明映射, map[string]string !important声明映射
func parseStyleDecls(raw string) (map[string]string, map[string]string) {
	raw = stripCSSComments(raw)
	if strings.TrimSpace(raw) == "" {
		return nil, nil
	}
	var normal map[string]string
	var important map[string]string
	n := len(raw)
	start := 0
	var quote byte
	parenDepth := 0
	addDecl := func(decl string) {
		colon := -1
		var q byte
		pd := 0
		for i := 0; i < len(decl); i++ {
			ch := decl[i]
			if q != 0 {
				if ch == '\\' && i+1 < len(decl) {
					i++
					continue
				}
				if ch == q {
					q = 0
				}
				continue
			}
			switch ch {
			case '\'', '"':
				q = ch
			case '(':
				pd++
			case ')':
				if pd > 0 {
					pd--
				}
			case ':':
				if pd == 0 {
					colon = i
				}
			}
			if colon >= 0 {
				break
			}
		}
		if colon < 0 {
			return
		}
		k := strings.ToLower(strings.TrimSpace(decl[:colon]))
		v, isImp := stripImportantSuffix(strings.TrimSpace(decl[colon+1:]))
		if k == "" || v == "" {
			return
		}
		if isImp {
			if important == nil {
				important = make(map[string]string)
			}
			important[k] = v
			return
		}
		if normal == nil {
			normal = make(map[string]string)
		}
		normal[k] = v
	}
	for i := 0; i < n; i++ {
		ch := raw[i]
		if quote != 0 {
			if ch == '\\' && i+1 < n {
				i++
				continue
			}
			if ch == quote {
				quote = 0
			}
			continue
		}
		switch ch {
		case '\'', '"':
			quote = ch
		case '(':
			parenDepth++
		case ')':
			if parenDepth > 0 {
				parenDepth--
			}
		case ';':
			if parenDepth == 0 {
				addDecl(raw[start:i])
				start = i + 1
			}
		}
	}
	if start < n {
		addDecl(raw[start:])
	}
	return normal, important
}

// parseInlineStyle 以引号与括号词法感知方式解析内联CSS style声明串，剥离注释并按!important优先级合并
// 入参: raw style属性文本
// 返回: map[string]string 小写属性映射
func parseInlineStyle(raw string) map[string]string {
	normal, important := parseStyleDecls(raw)
	if len(important) == 0 {
		return normal
	}
	if normal == nil {
		return important
	}
	for k, v := range important {
		normal[k] = v
	}
	return normal
}

// findCSSDelim 在跳过引号字符串与括号内容的前提下查找目标分隔字符位置
// 入参: s CSS文本, target 目标分隔字节
// 返回: int 匹配偏移，未找到返回-1
func findCSSDelim(s string, target byte) int {
	var quote byte
	parenDepth := 0
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if quote != 0 {
			if ch == '\\' && i+1 < len(s) {
				i++
				continue
			}
			if ch == quote {
				quote = 0
			}
			continue
		}
		switch ch {
		case '\'', '"':
			quote = ch
		case '(':
			parenDepth++
		case ')':
			if parenDepth > 0 {
				parenDepth--
			}
		default:
			if ch == target && parenDepth == 0 {
				return i
			}
		}
	}
	return -1
}

// parseCSSBlock 解析<style>块内的基础CSS规则（支持标签、类、ID、后代组合与逗号分组）
// 入参: text 样式表文本, startOrder 起始规则序号
// 返回: []cssRule 解析得到的CSS规则列表
func parseCSSBlock(text string, startOrder int) []cssRule {
	clean := stripCSSComments(text)
	var rules []cssRule
	order := startOrder
	i := 0
	n := len(clean)
	for i < n {
		for i < n && (clean[i] == ' ' || clean[i] == '\t' || clean[i] == '\n' || clean[i] == '\r') {
			i++
		}
		if i >= n {
			break
		}
		if clean[i] == '@' {
			i = skipAtRule(clean, i)
			continue
		}
		open := findCSSDelim(clean[i:], '{')
		if open < 0 {
			break
		}
		selText := strings.TrimSpace(clean[i : i+open])
		i += open + 1
		closeIdx := findCSSDelim(clean[i:], '}')
		if closeIdx < 0 {
			break
		}
		body := clean[i : i+closeIdx]
		i += closeIdx + 1
		decls, imp := parseStyleDecls(body)
		if (len(decls) == 0 && len(imp) == 0) || selText == "" {
			continue
		}
		var sels []cssSelector
		for part := range strings.SplitSeq(selText, ",") {
			if sel, ok := parseCSSSelector(part); ok {
				sels = append(sels, sel)
			}
		}
		if len(sels) > 0 {
			order++
			rules = append(rules, cssRule{selectors: sels, decls: decls, important: imp, order: order})
		}
	}
	return rules
}

// stripCSSComments 以引号字符串词法感知方式移除CSS文本中的块注释
// 入参: s 原始CSS文本
// 返回: string 去除注释后的文本
func stripCSSComments(s string) string {
	if !strings.Contains(s, "/*") {
		return s
	}
	var sb strings.Builder
	sb.Grow(len(s))
	n := len(s)
	last := 0
	var quote byte
	for i := 0; i < n; i++ {
		ch := s[i]
		if quote != 0 {
			if ch == '\\' && i+1 < n {
				i++
				continue
			}
			if ch == quote {
				quote = 0
			}
			continue
		}
		if ch == '\'' || ch == '"' {
			quote = ch
			continue
		}
		if ch == '/' && i+1 < n && s[i+1] == '*' {
			sb.WriteString(s[last:i])
			end := strings.Index(s[i+2:], "*/")
			if end < 0 {
				return sb.String()
			}
			i += 2 + end + 1
			last = i + 1
		}
	}
	if last < n {
		sb.WriteString(s[last:])
	}
	return sb.String()
}

// skipAtRule 以引号字符串与括号词法感知方式跳过CSS中以@开头的规则或嵌套块
// 入参: s CSS文本, pos @起始偏移
// 返回: int 跳过后的位置
func skipAtRule(s string, pos int) int {
	n := len(s)
	braceDepth := 0
	parenDepth := 0
	var quote byte
	for pos < n {
		ch := s[pos]
		if quote != 0 {
			if ch == '\\' && pos+1 < n {
				pos += 2
				continue
			}
			if ch == quote {
				quote = 0
			}
			pos++
			continue
		}
		if ch == '/' && pos+1 < n && s[pos+1] == '*' {
			end := strings.Index(s[pos+2:], "*/")
			if end < 0 {
				return n
			}
			pos += 2 + end + 2
			continue
		}
		switch ch {
		case '\'', '"':
			quote = ch
		case '(':
			parenDepth++
		case ')':
			if parenDepth > 0 {
				parenDepth--
			}
		case ';':
			if braceDepth == 0 && parenDepth == 0 {
				return pos + 1
			}
		case '{':
			if parenDepth == 0 {
				braceDepth++
			}
		case '}':
			if parenDepth == 0 {
				braceDepth--
				if braceDepth <= 0 {
					return pos + 1
				}
			}
		}
		pos++
	}
	return n
}

// parseCSSSelector 解析单个支持后代组合的CSS选择器并计算特异性权重，拒绝空#、空.、多冲突ID及不支持的组合子
// 入参: raw 单个选择器文本
// 返回: cssSelector 选择器结构, bool 是否合法
func parseCSSSelector(raw string) (cssSelector, bool) {
	tokens := strings.Fields(raw)
	if len(tokens) == 0 {
		return cssSelector{}, false
	}
	var sel cssSelector
	for _, tok := range tokens {
		if strings.ContainsAny(tok, ">+~:[]") {
			return cssSelector{}, false
		}
		var simp cssSimpleSelector
		i := 0
		for i < len(tok) {
			switch tok[i] {
			case '#':
				i++
				start := i
				for i < len(tok) && tok[i] != '#' && tok[i] != '.' {
					i++
				}
				if i == start {
					return cssSelector{}, false
				}
				id := tok[start:i]
				if simp.id != "" && simp.id != id {
					return cssSelector{}, false
				}
				simp.id = id
				sel.spec += 10000
			case '.':
				i++
				start := i
				for i < len(tok) && tok[i] != '#' && tok[i] != '.' {
					i++
				}
				if i == start {
					return cssSelector{}, false
				}
				simp.classes = append(simp.classes, tok[start:i])
				sel.spec += 100
			default:
				start := i
				for i < len(tok) && tok[i] != '#' && tok[i] != '.' {
					i++
				}
				tag := strings.ToLower(tok[start:i])
				if tag != "*" {
					if strings.ContainsRune(tag, '*') {
						return cssSelector{}, false
					}
					simp.tag = tag
					sel.spec++
				}
			}
		}
		sel.parts = append(sel.parts, simp)
	}
	return sel, len(sel.parts) > 0
}

// matchCSSSelector 判断选择器链是否匹配以当前节点结尾的祖先节点路径
// 入参: sel 选择器, chain 从根到当前节点的路径
// 返回: bool 是否匹配
func matchCSSSelector(sel cssSelector, chain []*svgNode) bool {
	if len(sel.parts) == 0 || len(chain) == 0 {
		return false
	}
	if !matchSimpleSelector(sel.parts[len(sel.parts)-1], chain[len(chain)-1]) {
		return false
	}
	pi := len(sel.parts) - 2
	for ci := len(chain) - 2; ci >= 0 && pi >= 0; ci-- {
		if matchSimpleSelector(sel.parts[pi], chain[ci]) {
			pi--
		}
	}
	return pi < 0
}

// buildCSSRuleIndex 按选择器最右端关键特征(ID/Class/Tag/Universal)构建只读规则桶索引
// 入参: rules 文档解析得到的全部CSS规则切片
// 返回: cssRuleIndex 只读规则桶索引
func buildCSSRuleIndex(rules []cssRule) cssRuleIndex {
	var idx cssRuleIndex
	for ri, rule := range rules {
		for _, sel := range rule.selectors {
			if len(sel.parts) == 0 {
				continue
			}
			entry := cssIndexedSelector{ruleIdx: ri, sel: sel}
			last := sel.parts[len(sel.parts)-1]
			switch {
			case last.id != "":
				if idx.byID == nil {
					idx.byID = make(map[string][]cssIndexedSelector)
				}
				idx.byID[last.id] = append(idx.byID[last.id], entry)
			case len(last.classes) > 0:
				if idx.byClass == nil {
					idx.byClass = make(map[string][]cssIndexedSelector)
				}
				c0 := last.classes[0]
				idx.byClass[c0] = append(idx.byClass[c0], entry)
			case last.tag != "":
				if idx.byTag == nil {
					idx.byTag = make(map[string][]cssIndexedSelector)
				}
				idx.byTag[last.tag] = append(idx.byTag[last.tag], entry)
			default:
				idx.universal = append(idx.universal, entry)
			}
		}
	}
	return idx
}

// matchSimpleSelector 判断单个复合简单选择器是否匹配目标SVG节点
// 入参: simp 简单选择器, node 目标节点
// 返回: bool 是否匹配
func matchSimpleSelector(simp cssSimpleSelector, node *svgNode) bool {
	if simp.tag != "" && node.tag != simp.tag {
		return false
	}
	if simp.id != "" && node.id != simp.id {
		return false
	}
	for _, cls := range simp.classes {
		if !slices.Contains(node.classes, cls) {
			return false
		}
	}
	return true
}
