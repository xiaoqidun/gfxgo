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
	"math"
	"strconv"
	"strings"

	"github.com/xiaoqidun/gfxgo"
)

// namedColors 保存W3C CSS Color 4全部148个标准命名颜色RGB值
var namedColors = map[string][3]uint8{
	"aliceblue":            {240, 248, 255},
	"antiquewhite":         {250, 235, 215},
	"aqua":                 {0, 255, 255},
	"aquamarine":           {127, 255, 212},
	"azure":                {240, 255, 255},
	"beige":                {245, 245, 220},
	"bisque":               {255, 228, 196},
	"black":                {0, 0, 0},
	"blanchedalmond":       {255, 235, 205},
	"blue":                 {0, 0, 255},
	"blueviolet":           {138, 43, 226},
	"brown":                {165, 42, 42},
	"burlywood":            {222, 184, 135},
	"cadetblue":            {95, 158, 160},
	"chartreuse":           {127, 255, 0},
	"chocolate":            {210, 105, 30},
	"coral":                {255, 127, 80},
	"cornflowerblue":       {100, 149, 237},
	"cornsilk":             {255, 248, 220},
	"crimson":              {220, 20, 60},
	"cyan":                 {0, 255, 255},
	"darkblue":             {0, 0, 139},
	"darkcyan":             {0, 139, 139},
	"darkgoldenrod":        {184, 134, 11},
	"darkgray":             {169, 169, 169},
	"darkgreen":            {0, 100, 0},
	"darkgrey":             {169, 169, 169},
	"darkkhaki":            {189, 183, 107},
	"darkmagenta":          {139, 0, 139},
	"darkolivegreen":       {85, 107, 47},
	"darkorange":           {255, 140, 0},
	"darkorchid":           {153, 50, 204},
	"darkred":              {139, 0, 0},
	"darksalmon":           {233, 150, 122},
	"darkseagreen":         {143, 188, 143},
	"darkslateblue":        {72, 61, 139},
	"darkslategray":        {47, 79, 79},
	"darkslategrey":        {47, 79, 79},
	"darkturquoise":        {0, 206, 209},
	"darkviolet":           {148, 0, 211},
	"deeppink":             {255, 20, 147},
	"deepskyblue":          {0, 191, 255},
	"dimgray":              {105, 105, 105},
	"dimgrey":              {105, 105, 105},
	"dodgerblue":           {30, 144, 255},
	"firebrick":            {178, 34, 34},
	"floralwhite":          {255, 250, 240},
	"forestgreen":          {34, 139, 34},
	"fuchsia":              {255, 0, 255},
	"gainsboro":            {220, 220, 220},
	"ghostwhite":           {248, 248, 255},
	"gold":                 {255, 215, 0},
	"goldenrod":            {218, 165, 32},
	"gray":                 {128, 128, 128},
	"green":                {0, 128, 0},
	"greenyellow":          {173, 255, 47},
	"grey":                 {128, 128, 128},
	"honeydew":             {240, 255, 240},
	"hotpink":              {255, 105, 180},
	"indianred":            {205, 92, 92},
	"indigo":               {75, 0, 130},
	"ivory":                {255, 255, 240},
	"khaki":                {240, 230, 140},
	"lavender":             {230, 230, 250},
	"lavenderblush":        {255, 240, 245},
	"lawngreen":            {124, 252, 0},
	"lemonchiffon":         {255, 250, 205},
	"lightblue":            {173, 216, 230},
	"lightcoral":           {240, 128, 128},
	"lightcyan":            {224, 255, 255},
	"lightgoldenrodyellow": {250, 250, 210},
	"lightgray":            {211, 211, 211},
	"lightgreen":           {144, 238, 144},
	"lightgrey":            {211, 211, 211},
	"lightpink":            {255, 182, 193},
	"lightsalmon":          {255, 160, 122},
	"lightseagreen":        {32, 178, 170},
	"lightskyblue":         {135, 206, 250},
	"lightslategray":       {119, 136, 153},
	"lightslategrey":       {119, 136, 153},
	"lightsteelblue":       {176, 196, 222},
	"lightyellow":          {255, 255, 224},
	"lime":                 {0, 255, 0},
	"limegreen":            {50, 205, 50},
	"linen":                {250, 240, 230},
	"magenta":              {255, 0, 255},
	"maroon":               {128, 0, 0},
	"mediumaquamarine":     {102, 205, 170},
	"mediumblue":           {0, 0, 205},
	"mediumorchid":         {186, 85, 211},
	"mediumpurple":         {147, 112, 219},
	"mediumseagreen":       {60, 179, 113},
	"mediumslateblue":      {123, 104, 238},
	"mediumspringgreen":    {0, 250, 154},
	"mediumturquoise":      {72, 209, 204},
	"mediumvioletred":      {199, 21, 133},
	"midnightblue":         {25, 25, 112},
	"mintcream":            {245, 255, 250},
	"mistyrose":            {255, 228, 225},
	"moccasin":             {255, 228, 181},
	"navajowhite":          {255, 222, 173},
	"navy":                 {0, 0, 128},
	"oldlace":              {253, 245, 230},
	"olive":                {128, 128, 0},
	"olivedrab":            {107, 142, 35},
	"orange":               {255, 165, 0},
	"orangered":            {255, 69, 0},
	"orchid":               {218, 112, 214},
	"palegoldenrod":        {238, 232, 170},
	"palegreen":            {152, 251, 152},
	"paleturquoise":        {175, 238, 238},
	"palevioletred":        {219, 112, 147},
	"papayawhip":           {255, 239, 213},
	"peachpuff":            {255, 218, 185},
	"peru":                 {205, 133, 63},
	"pink":                 {255, 192, 203},
	"plum":                 {221, 160, 221},
	"powderblue":           {176, 224, 230},
	"purple":               {128, 0, 128},
	"rebeccapurple":        {102, 51, 153},
	"red":                  {255, 0, 0},
	"rosybrown":            {188, 143, 143},
	"royalblue":            {65, 105, 225},
	"saddlebrown":          {139, 69, 19},
	"salmon":               {250, 128, 114},
	"sandybrown":           {244, 164, 96},
	"seagreen":             {46, 139, 87},
	"seashell":             {255, 245, 238},
	"sienna":               {160, 82, 45},
	"silver":               {192, 192, 192},
	"skyblue":              {135, 206, 235},
	"slateblue":            {106, 90, 205},
	"slategray":            {112, 128, 144},
	"slategrey":            {112, 128, 144},
	"snow":                 {255, 250, 250},
	"springgreen":          {0, 255, 127},
	"steelblue":            {70, 130, 180},
	"tan":                  {210, 180, 140},
	"teal":                 {0, 128, 128},
	"thistle":              {216, 191, 216},
	"tomato":               {255, 99, 71},
	"turquoise":            {64, 224, 208},
	"violet":               {238, 130, 238},
	"wheat":                {245, 222, 179},
	"white":                {255, 255, 255},
	"whitesmoke":           {245, 245, 245},
	"yellow":               {255, 255, 0},
	"yellowgreen":          {154, 205, 50},
}

// formatHexColor 将非预乘Color编码为紧凑十六进制字符串（可简写时采用#rgb）与透明度
// 入参: c 浮点颜色
// 返回: string 十六进制颜色, float32 透明度
func formatHexColor(c gfxgo.Color) (string, float32) {
	const hexDigits = "0123456789abcdef"
	n := c.ToNRGBA8()
	if n.R>>4 == n.R&0xf && n.G>>4 == n.G&0xf && n.B>>4 == n.B&0xf {
		var buf [4]byte
		buf[0] = '#'
		buf[1] = hexDigits[n.R&0xf]
		buf[2] = hexDigits[n.G&0xf]
		buf[3] = hexDigits[n.B&0xf]
		return string(buf[:]), float32(n.A) / 255.0
	}
	var buf [7]byte
	buf[0] = '#'
	buf[1] = hexDigits[n.R>>4]
	buf[2] = hexDigits[n.R&0xf]
	buf[3] = hexDigits[n.G>>4]
	buf[4] = hexDigits[n.G&0xf]
	buf[5] = hexDigits[n.B>>4]
	buf[6] = hexDigits[n.B&0xf]
	return string(buf[:]), float32(n.A) / 255.0
}

// parsePaintValue 解析fill/stroke画刷值，支持none、纯色及带回退色的url(#id)引用
// 入参: raw 原始画刷字符串, currentColor 当前继承color值
// 返回: string 引用ID, gfxgo.Color 回退或纯色, bool 是否有效颜色, bool 是否显式none
func parsePaintValue(raw string, currentColor gfxgo.Color) (string, gfxgo.Color, bool, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", gfxgo.Transparent, false, false
	}
	if strings.EqualFold(s, "none") {
		return "", gfxgo.Transparent, false, true
	}
	if id, rest, ok := extractURLRef(s); ok {
		rest = strings.TrimSpace(rest)
		if rest == "" || strings.EqualFold(rest, "none") {
			return id, gfxgo.Transparent, false, false
		}
		col, okCol := parseColor(rest, currentColor)
		return id, col, okCol, false
	}
	col, ok := parseColor(s, currentColor)
	return "", col, ok, false
}

// extractURLRef 从字符串开头提取带#前缀的url(#id)引用并返回剩余文本，跳过引号内的右括号
// 入参: s 源字符串
// 返回: string 引用标识, string 剩余字符串, bool 是否匹配有效局部url引用
func extractURLRef(s string) (string, string, bool) {
	if len(s) < 6 || !strings.EqualFold(s[:4], "url(") {
		return "", s, false
	}
	i := 4
	for i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
		i++
	}
	if i >= len(s) {
		return "", s, false
	}
	var inner string
	if s[i] == '\'' || s[i] == '"' {
		q := s[i]
		i++
		start := i
		closed := false
		for i < len(s) {
			if s[i] == '\\' && i+1 < len(s) {
				i += 2
				continue
			}
			if s[i] == q {
				inner = strings.TrimSpace(s[start:i])
				i++
				closed = true
				break
			}
			i++
		}
		if !closed {
			return "", s, false
		}
		for i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
			i++
		}
		if i >= len(s) || s[i] != ')' {
			return "", s, false
		}
	} else {
		end := strings.IndexByte(s[i:], ')')
		if end < 0 {
			return "", s, false
		}
		inner = strings.TrimSpace(s[i : i+end])
		i += end
	}
	rest := s[i+1:]
	if !strings.HasPrefix(inner, "#") || len(inner) < 2 {
		return "", rest, false
	}
	return inner[1:], rest, true
}

// parseColor 解析CSS Color 4颜色文本（Hex、rgb/rgba、hsl/hsla、命名色、currentColor、transparent）
// 入参: raw 颜色文本, currentColor 当前color值
// 返回: gfxgo.Color 非预乘颜色, bool 是否解析成功
func parseColor(raw string, currentColor gfxgo.Color) (gfxgo.Color, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return gfxgo.Transparent, false
	}
	low := strings.ToLower(s)
	switch low {
	case "none":
		return gfxgo.Transparent, false
	case "transparent":
		return gfxgo.Transparent, true
	case "currentcolor":
		return currentColor, true
	}
	if low[0] == '#' {
		return parseHexColor(low[1:])
	}
	if strings.HasPrefix(low, "rgb(") || strings.HasPrefix(low, "rgba(") {
		return parseRGBColor(low)
	}
	if strings.HasPrefix(low, "hsl(") || strings.HasPrefix(low, "hsla(") {
		return parseHSLColor(low)
	}
	if rgb, ok := namedColors[low]; ok {
		return gfxgo.RGBA8(rgb[0], rgb[1], rgb[2], 255), true
	}
	return gfxgo.Transparent, false
}

// parseHexColor 解析3/4/6/8位十六进制颜色字符串
// 入参: hex 不含#前缀的十六进制文本
// 返回: gfxgo.Color 非预乘颜色, bool 是否合法
func parseHexColor(hex string) (gfxgo.Color, bool) {
	parseNib := func(b byte) (uint8, bool) {
		switch {
		case b >= '0' && b <= '9':
			return b - '0', true
		case b >= 'a' && b <= 'f':
			return b - 'a' + 10, true
		default:
			return 0, false
		}
	}
	parseByte := func(hi, lo byte) (uint8, bool) {
		a, ok1 := parseNib(hi)
		b, ok2 := parseNib(lo)
		return a<<4 | b, ok1 && ok2
	}
	switch len(hex) {
	case 3, 4:
		r, ok1 := parseNib(hex[0])
		g, ok2 := parseNib(hex[1])
		b, ok3 := parseNib(hex[2])
		a, ok4 := uint8(15), true
		if len(hex) == 4 {
			a, ok4 = parseNib(hex[3])
		}
		if !ok1 || !ok2 || !ok3 || !ok4 {
			return gfxgo.Transparent, false
		}
		return gfxgo.RGBA8(r*17, g*17, b*17, a*17), true
	case 6, 8:
		r, ok1 := parseByte(hex[0], hex[1])
		g, ok2 := parseByte(hex[2], hex[3])
		b, ok3 := parseByte(hex[4], hex[5])
		a, ok4 := uint8(255), true
		if len(hex) == 8 {
			a, ok4 = parseByte(hex[6], hex[7])
		}
		if !ok1 || !ok2 || !ok3 || !ok4 {
			return gfxgo.Transparent, false
		}
		return gfxgo.RGBA8(r, g, b, a), true
	default:
		return gfxgo.Transparent, false
	}
}

// parseRGBColor 解析CSS rgb()/rgba()函数（兼容逗号与空格斜杠语法及百分比通道）
// 入参: s 小写函数文本
// 返回: gfxgo.Color 非预乘颜色, bool 是否解析成功
func parseRGBColor(s string) (gfxgo.Color, bool) {
	open := strings.IndexByte(s, '(')
	if open < 0 || !strings.HasSuffix(s, ")") {
		return gfxgo.Transparent, false
	}
	tokens := splitFuncArgs(s[open+1 : len(s)-1])
	if len(tokens) != 3 && len(tokens) != 4 {
		return gfxgo.Transparent, false
	}
	parseCh := func(tok string) (float32, bool) {
		if strings.HasSuffix(tok, "%") {
			v, err := strconv.ParseFloat(strings.TrimSuffix(tok, "%"), 64)
			if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
				return 0, false
			}
			return float32(min(max(v/100.0, 0), 1)), true
		}
		v, err := strconv.ParseFloat(tok, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, false
		}
		return float32(min(max(v/255.0, 0), 1)), true
	}
	r, ok1 := parseCh(tokens[0])
	g, ok2 := parseCh(tokens[1])
	b, ok3 := parseCh(tokens[2])
	if !ok1 || !ok2 || !ok3 {
		return gfxgo.Transparent, false
	}
	a := float32(1)
	if len(tokens) == 4 {
		av, okA := parseOpacity(tokens[3])
		if !okA {
			return gfxgo.Transparent, false
		}
		a = av
	}
	return gfxgo.Color{R: r, G: g, B: b, A: a}, true
}

// parseHSLColor 解析CSS hsl()/hsla()函数（兼容deg/rad/grad/turn角度与空格斜杠语法）
// 入参: s 小写函数文本
// 返回: gfxgo.Color 非预乘颜色, bool 是否解析成功
func parseHSLColor(s string) (gfxgo.Color, bool) {
	open := strings.IndexByte(s, '(')
	if open < 0 || !strings.HasSuffix(s, ")") {
		return gfxgo.Transparent, false
	}
	tokens := splitFuncArgs(s[open+1 : len(s)-1])
	if len(tokens) != 3 && len(tokens) != 4 {
		return gfxgo.Transparent, false
	}
	h, okH := parseHueDeg(tokens[0])
	sat, okS := parsePercentUnit(tokens[1])
	lit, okL := parsePercentUnit(tokens[2])
	if !okH || !okS || !okL {
		return gfxgo.Transparent, false
	}
	a := float32(1)
	if len(tokens) == 4 {
		av, okA := parseOpacity(tokens[3])
		if !okA {
			return gfxgo.Transparent, false
		}
		a = av
	}
	r, g, b := hslToRGB(h, sat, lit)
	return gfxgo.Color{R: float32(r), G: float32(g), B: float32(b), A: a}, true
}

// splitFuncArgs 按逗号、空白与斜杠切分CSS函数参数列表
// 入参: raw 括号内部参数串
// 返回: []string 参数词元切片
func splitFuncArgs(raw string) []string {
	return strings.FieldsFunc(raw, func(r rune) bool {
		return r == ',' || r == '/' || r == ' ' || r == '\t' || r == '\n' || r == '\r'
	})
}

// parseHueDeg 解析CSS色相角度并归一化至[0,360)度
// 入参: tok 角度词元
// 返回: float64 角度值, bool 是否合法
func parseHueDeg(tok string) (float64, bool) {
	scale := 1.0
	switch {
	case strings.HasSuffix(tok, "deg"):
		tok = strings.TrimSuffix(tok, "deg")
	case strings.HasSuffix(tok, "grad"):
		tok = strings.TrimSuffix(tok, "grad")
		scale = 0.9
	case strings.HasSuffix(tok, "rad"):
		tok = strings.TrimSuffix(tok, "rad")
		scale = 180.0 / math.Pi
	case strings.HasSuffix(tok, "turn"):
		tok = strings.TrimSuffix(tok, "turn")
		scale = 360.0
	}
	v, err := strconv.ParseFloat(tok, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	deg := math.Mod(v*scale, 360)
	if deg < 0 {
		deg += 360
	}
	return deg, true
}

// parsePercentUnit 解析百分比或单位数值并钳位至[0,1]
// 入参: tok 词元
// 返回: float64 归一化值, bool 是否合法
func parsePercentUnit(tok string) (float64, bool) {
	div := 1.0
	if strings.HasSuffix(tok, "%") {
		tok = strings.TrimSuffix(tok, "%")
		div = 100.0
	}
	v, err := strconv.ParseFloat(tok, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return min(max(v/div, 0), 1), true
}

// hslToRGB 将HSL分量转换为归一化sRGB三原色
// 入参: h 色相度[0,360), s 饱和度[0,1], l 亮度[0,1]
// 返回: float64 R, float64 G, float64 B
func hslToRGB(h, s, l float64) (float64, float64, float64) {
	if s == 0 {
		return l, l, l
	}
	c := (1 - math.Abs(2*l-1)) * s
	hp := h / 60.0
	x := c * (1 - math.Abs(math.Mod(hp, 2)-1))
	m := l - c*0.5
	var r1, g1, b1 float64
	switch {
	case hp < 1:
		r1, g1, b1 = c, x, 0
	case hp < 2:
		r1, g1, b1 = x, c, 0
	case hp < 3:
		r1, g1, b1 = 0, c, x
	case hp < 4:
		r1, g1, b1 = 0, x, c
	case hp < 5:
		r1, g1, b1 = x, 0, c
	default:
		r1, g1, b1 = c, 0, x
	}
	return r1 + m, g1 + m, b1 + m
}

// parseBlendModeChecked 将W3C CSS mix-blend-mode名称映射为gfxgo.BlendMode并指示是否合法
// 入参: name 混合模式名称
// 返回: gfxgo.BlendMode 混合模式, bool 是否合法
func parseBlendModeChecked(name string) (gfxgo.BlendMode, bool) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "normal":
		return gfxgo.BlendNormal, true
	case "multiply":
		return gfxgo.BlendMultiply, true
	case "screen":
		return gfxgo.BlendScreen, true
	case "overlay":
		return gfxgo.BlendOverlay, true
	case "darken":
		return gfxgo.BlendDarken, true
	case "lighten":
		return gfxgo.BlendLighten, true
	case "color-dodge":
		return gfxgo.BlendColorDodge, true
	case "color-burn":
		return gfxgo.BlendColorBurn, true
	case "hard-light":
		return gfxgo.BlendHardLight, true
	case "soft-light":
		return gfxgo.BlendSoftLight, true
	case "difference":
		return gfxgo.BlendDifference, true
	case "exclusion":
		return gfxgo.BlendExclusion, true
	case "hue":
		return gfxgo.BlendHue, true
	case "saturation":
		return gfxgo.BlendSaturation, true
	case "color":
		return gfxgo.BlendColor, true
	case "luminosity":
		return gfxgo.BlendLuminosity, true
	default:
		return gfxgo.BlendNormal, false
	}
}

// parseBlendMode 将W3C CSS mix-blend-mode名称映射为gfxgo.BlendMode
// 入参: name 混合模式名称
// 返回: gfxgo.BlendMode 混合模式
func parseBlendMode(name string) gfxgo.BlendMode {
	m, _ := parseBlendModeChecked(name)
	return m
}
