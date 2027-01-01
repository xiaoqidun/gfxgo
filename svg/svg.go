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
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"image"
	"image/color"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/xiaoqidun/gfxgo"
)

// 路径合并策略、光栅回退默认参数、长定义哈希阈值与内部定义ID前缀常量
const (
	PathMergeOff PathMergeMode = iota
	PathMergeAuto
	PathMergeFull
	defaultFallbackDPI        = 150.0
	fallbackPlatformMaxPixels = int64(((uint64(1) << (31 + (^uint(0)>>63)*16)) - 1) / 4)
	defIDPrefix               = "_d"
	defHashKeyThreshold       = 256
)

// SVG容器帧类型枚举
const (
	frameLayer frameKind = iota
	frameTag
)

// xmlEscaper 提供共享只读XML属性转义器，避免热路径重复构造
var xmlEscaper = strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&quot;", "'", "&#39;")

// PathMergeMode 定义SVG纯色填充路径合并策略
type PathMergeMode uint8

// PathMergeOptions 配置SVG纯色填充路径合并策略与自动窗口上限
type PathMergeOptions struct {
	Mode      PathMergeMode
	MaxExtent float64
	MaxOps    int
	MaxBytes  int
}

// EncodeOptions 配置SVG 2矢量导出尺寸、单位、变换、背景、精度、光栅回退、路径合并、元数据与资源外置钩子
type EncodeOptions struct {
	Width          float64
	Height         float64
	Unit           string
	Transform      gfxgo.Matrix
	Background     *gfxgo.Color
	Precision      int
	FallbackDPI    float64
	FallbackLimits gfxgo.Limits
	PathMerge      PathMergeOptions
	Metadata       string
	ImageHref      func(surface *gfxgo.Surface) (string, error)
}

// TextSpan 描述SVG文本元素解析后的位置、排版样式与原始文本内容
type TextSpan struct {
	X          float64
	Y          float64
	Text       string
	FontFamily string
	FontSize   float64
	FontWeight string
	FontStyle  string
	TextAnchor string
}

// FilterDef 描述SVG滤镜定义节点的标识、属性与原始内部XML片段
type FilterDef struct {
	ID     string
	Attrs  map[string]string
	RawXML []byte
}

// ForeignObject 描述SVG外部对象元素的边界、属性与原始内部XML片段
type ForeignObject struct {
	Bounds gfxgo.Rect
	Attrs  map[string]string
	RawXML []byte
}

// DecodeOptions 配置SVG解析与场景构建的物理分辨率、默认视口、资源限额、继承色与可选扩展回调
type DecodeOptions struct {
	DPI                  float64
	DefaultWidth         float64
	DefaultHeight        float64
	Limits               gfxgo.Limits
	CurrentColor         *gfxgo.Color
	ResolveImage         func(ctx context.Context, href string) (*gfxgo.Surface, error)
	ResolveText          func(ctx context.Context, span TextSpan) (gfxgo.Path, error)
	ResolveFilter        func(ctx context.Context, def FilterDef) (gfxgo.Filter, error)
	ResolveForeignObject func(ctx context.Context, obj ForeignObject) (*gfxgo.Scene, error)
}

// svgMaskKey 按掩码表面ID与染色RGBA值唯一标识可复用的掩码Data URI
type svgMaskKey struct {
	id   uint64
	rgba uint32
}

// svgGlyphKey 按字体面唯一ID与字形编号唯一标识复用的SVG字形路径定义
type svgGlyphKey struct {
	fontID uint64
	gid    uint32
}

// svgCtxWriter 在PNG编码写入分块时检查上下文取消
type svgCtxWriter struct {
	ctx context.Context
	w   io.Writer
}

// frameKind 标识统一XML容器栈中的帧类别（图层或语义标签）
type frameKind uint8

// containerFrame 描述统一XML容器栈中的单个图层或语义标签节点，支持交错安全拆分重开与局部捕获
type containerFrame struct {
	kind         frameKind
	openXML      string
	reopenXML    string
	closeXML     string
	hidden       bool
	capture      bool
	captureRoot  bool
	deferred     bool
	filterMargin int
}

// layerScanEntry 记录场景复杂度预扫描中的活动图层序号与隔离边界标记
type layerScanEntry struct {
	seq      int
	isolated bool
}

// layerComplexityScanner 轻量预扫描场景以识别依赖父背景的复杂图层及其最小隔离捕获边界
type layerComplexityScanner struct {
	ctx           context.Context
	nextSeq       int
	stack         []layerScanEntry
	captureLayers map[int]bool
	rootBackdrop  bool
}

// defRegistry 维护文档级defs缓冲、短长模板双表内容去重索引、全文档ID占用集合、复用的PNG编码器与图像掩码字形缓存
type defRegistry struct {
	nextID     int
	ids        map[string]string
	largeIDs   map[[32]byte]string
	usedIDs    map[string]struct{}
	buf        bytes.Buffer
	pngEnc     *gfxgo.PNGEncoder
	imageHrefs map[uint64]string
	maskURIs   map[svgMaskKey]string
	glyphIDs   map[svgGlyphKey]string
}

// encoder 实现gfxgo.Target与gfxgo.GlyphRunTarget接口，单遍构建SVG 2 defs定义区与正文图元流
type encoder struct {
	ctx                 context.Context
	opts                EncodeOptions
	rootMat             gfxgo.Matrix
	viewport            gfxgo.Rect
	width               float64
	height              float64
	prec                int
	fallbackDPI         float64
	merge               PathMergeOptions
	defs                *defRegistry
	body                bytes.Buffer
	frames              []containerFrame
	hiddenDepth         int
	layerSeq            int
	captureLayers       map[int]bool
	captureDepth        int
	captureRec          *gfxgo.Recorder
	captureSpec         gfxgo.LayerSpec
	captureMat          gfxgo.Matrix
	captureBlend        string
	captureFilterCur    int
	captureFilterMax    int
	captureGlobalFilter bool
	hasPending          bool
	pendingFill         string
	pendingData         []byte
	pendingCursor       pathCursor
	pendingBox          fixedBox
	pendingOps          int
	numBuf              [64]byte
	pathBuf             []byte
}

// Encode 将不可变gfxgo.Scene序列化为紧凑SVG 2矢量文档
// 入参: ctx 取消上下文, scene 源场景, w 输出流, opts 导出选项
// 返回: error 导出或取消错误
func Encode(ctx context.Context, scene *gfxgo.Scene, w io.Writer, opts EncodeOptions) error {
	if w == nil {
		return gfxgo.ErrInvalid
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	prec := opts.Precision
	if prec <= 0 {
		prec = 3
	}
	dpi := opts.FallbackDPI
	if dpi <= 0 {
		dpi = defaultFallbackDPI
	}
	rootMat := opts.Transform
	if rootMat.IsZero() {
		rootMat = gfxgo.Identity()
	}
	validDim := func(v float64) bool {
		return v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0)
	}
	width, height := opts.Width, opts.Height
	if !validDim(width) {
		width = 0
	}
	if !validDim(height) {
		height = 0
	}
	if (width == 0 || height == 0) && scene != nil {
		b := scene.Bounds()
		if !b.Empty() && !rootMat.IsIdentity() {
			b = b.Transform(rootMat)
		}
		if width == 0 && validDim(b.Max.X) {
			width = b.Max.X
		}
		if height == 0 && validDim(b.Max.Y) {
			height = b.Max.Y
		}
	}
	var vp gfxgo.Rect
	if width > 0 && height > 0 {
		vp = gfxgo.RectXYWH(0, 0, width, height)
	}
	enc := &encoder{
		ctx:         ctx,
		opts:        opts,
		rootMat:     rootMat,
		viewport:    vp,
		width:       width,
		height:      height,
		prec:        prec,
		fallbackDPI: dpi,
		merge:       opts.PathMerge.normalize(),
		defs: &defRegistry{
			ids:        make(map[string]string),
			usedIDs:    make(map[string]struct{}),
			imageHrefs: make(map[uint64]string),
			maskURIs:   make(map[svgMaskKey]string),
			glyphIDs:   make(map[svgGlyphKey]string),
		},
	}
	if err := enc.encodeScene(scene, opts.Background); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	bw := bufio.NewWriterSize(w, 64<<10)
	_, _ = bw.WriteString(`<svg xmlns="http://www.w3.org/2000/svg" width="`)
	_, _ = bw.WriteString(enc.fmtNum(width))
	_, _ = bw.WriteString(xmlEscaper.Replace(opts.Unit))
	_, _ = bw.WriteString(`" height="`)
	_, _ = bw.WriteString(enc.fmtNum(height))
	_, _ = bw.WriteString(xmlEscaper.Replace(opts.Unit))
	_, _ = bw.WriteString(`" viewBox="0 0 `)
	_, _ = bw.WriteString(enc.fmtNum(width))
	_ = bw.WriteByte(' ')
	_, _ = bw.WriteString(enc.fmtNum(height))
	_, _ = bw.WriteString(`">`)
	if opts.Metadata != "" {
		_, _ = bw.WriteString(opts.Metadata)
	}
	if enc.defs.buf.Len() > 0 {
		_, _ = bw.WriteString(`<defs>`)
		_, _ = bw.Write(enc.defs.buf.Bytes())
		_, _ = bw.WriteString(`</defs>`)
	}
	_, _ = bw.Write(enc.body.Bytes())
	_, _ = bw.WriteString(`</svg>`)
	return bw.Flush()
}

// Parse 解析SVG文档流为可复用的不可变Document对象，供多次不同配置构建场景
// 入参: ctx 取消上下文, r SVG输入流, opts 解析选项
// 返回: *Document 已解析SVG文档, error 解析或取消错误
func Parse(ctx context.Context, r io.Reader, opts DecodeOptions) (*Document, error) {
	return parseSVGDocument(ctx, r, opts)
}

// Decode 一步完成SVG文档解析并求值生成不可变gfxgo.Scene
// 入参: ctx 取消上下文, r SVG输入流, opts 解码选项
// 返回: *gfxgo.Scene 场景对象, error 解析或取消错误
func Decode(ctx context.Context, r io.Reader, opts DecodeOptions) (*gfxgo.Scene, error) {
	doc, err := parseSVGDocument(ctx, r, opts)
	if err != nil {
		return nil, err
	}
	return doc.BuildScene(ctx, opts)
}

// svgBlendName 将BlendMode映射为W3C CSS mix-blend-mode标准名称
// 入参: mode 混合模式
// 返回: string CSS混合模式名称
func svgBlendName(mode gfxgo.BlendMode) string {
	switch mode {
	case gfxgo.BlendMultiply:
		return "multiply"
	case gfxgo.BlendScreen:
		return "screen"
	case gfxgo.BlendOverlay:
		return "overlay"
	case gfxgo.BlendDarken:
		return "darken"
	case gfxgo.BlendLighten:
		return "lighten"
	case gfxgo.BlendColorDodge:
		return "color-dodge"
	case gfxgo.BlendColorBurn:
		return "color-burn"
	case gfxgo.BlendHardLight:
		return "hard-light"
	case gfxgo.BlendSoftLight:
		return "soft-light"
	case gfxgo.BlendDifference:
		return "difference"
	case gfxgo.BlendExclusion:
		return "exclusion"
	case gfxgo.BlendHue:
		return "hue"
	case gfxgo.BlendSaturation:
		return "saturation"
	case gfxgo.BlendColor:
		return "color"
	case gfxgo.BlendLuminosity:
		return "luminosity"
	default:
		return ""
	}
}

// isPorterDuffBlend 判断混合模式是否为超出SVG 2 mix-blend-mode的12种Porter-Duff合成模式
// 入参: mode 混合模式
// 返回: bool 是否为Porter-Duff合成模式
func isPorterDuffBlend(mode gfxgo.BlendMode) bool {
	return mode != gfxgo.BlendNormal && svgBlendName(mode) == ""
}

// layerNeedsBackdrop 判断图层是否依赖下方已绘制累积背景进行合成或滤镜
// 入参: spec 图层配置
// 返回: bool 是否依赖父背景
func layerNeedsBackdrop(spec gfxgo.LayerSpec) bool {
	return spec.BackdropFilter != nil || isPorterDuffBlend(spec.Blend) || (spec.Knockout && !spec.Isolated)
}

// layerNeedsRaster 判断图层是否包含超出SVG 2原生能力的滤镜、挖空或Porter-Duff合成属性
// 入参: spec 图层配置
// 返回: bool 是否需要光栅回退
func layerNeedsRaster(spec gfxgo.LayerSpec) bool {
	return spec.Filter != nil || spec.Knockout || spec.BackdropFilter != nil || isPorterDuffBlend(spec.Blend)
}

// isZeroPreservingSVGFilter 判断滤镜是否为全透明输入恒输出全透明的内置局部滤镜
// 入参: f 滤镜接口
// 返回: bool 是否保持全透明不变
func isZeroPreservingSVGFilter(f gfxgo.Filter) bool {
	switch flt := f.(type) {
	case gfxgo.BlurFilter, *gfxgo.BlurFilter,
		gfxgo.DropShadowFilter, *gfxgo.DropShadowFilter,
		gfxgo.InnerShadowFilter, *gfxgo.InnerShadowFilter,
		gfxgo.GlowFilter, *gfxgo.GlowFilter,
		gfxgo.SoftEdgeFilter, *gfxgo.SoftEdgeFilter:
		return true
	case gfxgo.ColorMatrixFilter:
		return !(flt.Matrix[19] > 0)
	case *gfxgo.ColorMatrixFilter:
		return flt == nil || !(flt.Matrix[19] > 0)
	}
	return false
}

// scanSceneComplexity 预扫描场景图层结构，定位需整体背景回退或最小隔离层捕获的复杂图层
// 入参: ctx 取消上下文, scene 待扫描场景
// 返回: bool 是否存在直达根画布的背景依赖层, map[int]bool 需局部光栅捕获的隔离祖先图层序号表, error 取消错误
func scanSceneComplexity(ctx context.Context, scene *gfxgo.Scene) (bool, map[int]bool, error) {
	if scene == nil || scene.Empty() {
		return false, nil, nil
	}
	sc := &layerComplexityScanner{ctx: ctx}
	if err := scene.Play(ctx, sc); err != nil {
		return false, nil, err
	}
	return sc.rootBackdrop, sc.captureLayers, nil
}

// unitBaseDPI 返回SVG长度单位对应的每英寸用户单位基准数
// 入参: unit SVG长度单位字符串
// 返回: float64 每英寸对应用户单位数
func unitBaseDPI(unit string) float64 {
	switch strings.ToLower(strings.TrimSpace(unit)) {
	case "px":
		return 96.0
	case "mm":
		return 25.4
	case "cm":
		return 2.54
	case "in":
		return 1.0
	case "pc":
		return 6.0
	default:
		return 72.0
	}
}

// validXMLAttrName 校验属性名是否为安全合法的XML无冒号属性名并禁止保留属性冲突
// 入参: name 候选属性名
// 返回: bool 是否合法安全
func validXMLAttrName(name string) bool {
	if name == "" || strings.EqualFold(name, "xmlns") {
		return false
	}
	if len(name) >= 3 && strings.EqualFold(name[:3], "xml") {
		return false
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		if i == 0 {
			if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
				return false
			}
		} else {
			if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.') {
				return false
			}
		}
	}
	return true
}

// isXMLNCNameStart 判断Unicode码点是否符合W3C XML 1.0 NCName首字符规范（不含冒号）
// 入参: r Unicode码点
// 返回: bool 是否为合法NCName首字符
func isXMLNCNameStart(r rune) bool {
	return (r >= 'A' && r <= 'Z') || r == '_' || (r >= 'a' && r <= 'z') ||
		(r >= 0xC0 && r <= 0xD6) || (r >= 0xD8 && r <= 0xF6) || (r >= 0xF8 && r <= 0x2FF) ||
		(r >= 0x370 && r <= 0x37D) || (r >= 0x37F && r <= 0x1FFF) || (r >= 0x200C && r <= 0x200D) ||
		(r >= 0x2070 && r <= 0x218F) || (r >= 0x2C00 && r <= 0x2FEF) || (r >= 0x3001 && r <= 0xD7FF) ||
		(r >= 0xF900 && r <= 0xFDCF) || (r >= 0xFDF0 && r <= 0xFFFD) || (r >= 0x10000 && r <= 0xEFFFF)
}

// isXMLNCNameChar 判断Unicode码点是否符合W3C XML 1.0 NCName非首字符规范（不含冒号）
// 入参: r Unicode码点
// 返回: bool 是否为合法NCName后续字符
func isXMLNCNameChar(r rune) bool {
	return isXMLNCNameStart(r) || r == '-' || r == '.' || (r >= '0' && r <= '9') ||
		r == 0xB7 || (r >= 0x0300 && r <= 0x036F) || (r >= 0x203F && r <= 0x2040)
}

// validXMLNCName 校验字符串是否为严格合法的XML NCName标识
// 入参: s 候选ID字符串
// 返回: bool 是否合法
func validXMLNCName(s string) bool {
	if s == "" || !utf8.ValidString(s) {
		return false
	}
	for i, r := range s {
		if i == 0 {
			if !isXMLNCNameStart(r) {
				return false
			}
		} else if !isXMLNCNameChar(r) {
			return false
		}
	}
	return true
}

// clampByte01 将[0,1]浮点分量四舍五入量化为8位字节
// 入参: v 浮点分量
// 返回: uint8 8位分量
func clampByte01(v float32) uint8 {
	if !(v > 0) {
		return 0
	}
	if v >= 1 {
		return 255
	}
	return uint8(math.Round(float64(v) * 255.0))
}

// buildCompactMaskImage 将单色Alpha掩码编码为极小调色板索引图像，避免32-bit RGBA膨胀
// 入参: ctx 取消上下文, mask 掩码表面, r8 红, g8 绿, b8 蓝, baseA 基础不透明度
// 返回: image.Image 紧凑调色板图像, error 取消错误
func buildCompactMaskImage(ctx context.Context, mask *gfxgo.Surface, r8, g8, b8 uint8, baseA float64) (image.Image, error) {
	w, h := mask.Width, mask.Height
	isAlpha8 := mask.Format == gfxgo.PixelAlpha8
	var alphaLUT [256]uint8
	for i := range 256 {
		if baseA >= 1 {
			alphaLUT[i] = uint8(i)
		} else {
			alphaLUT[i] = uint8(math.Round(float64(i) * baseA))
		}
	}
	var used [256]bool
	var idxMap [256]uint8
	var palColors color.Palette
	pal := image.NewPaletted(image.Rect(0, 0, w, h), nil)
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		dstRow := pal.Pix[y*pal.Stride:]
		if isAlpha8 {
			srcRow := mask.Data[y*mask.Stride:]
			for x := range w {
				a := alphaLUT[srcRow[x]]
				if !used[a] {
					used[a] = true
					idxMap[a] = uint8(len(palColors))
					if a == 0 {
						palColors = append(palColors, color.NRGBA{})
					} else {
						palColors = append(palColors, color.NRGBA{R: r8, G: g8, B: b8, A: a})
					}
				}
				dstRow[x] = idxMap[a]
			}
		} else {
			for x := range w {
				a := clampByte01(mask.PixelPremulAt(x, y).A * float32(baseA))
				if !used[a] {
					used[a] = true
					idxMap[a] = uint8(len(palColors))
					if a == 0 {
						palColors = append(palColors, color.NRGBA{})
					} else {
						palColors = append(palColors, color.NRGBA{R: r8, G: g8, B: b8, A: a})
					}
				}
				dstRow[x] = idxMap[a]
			}
		}
	}
	if len(palColors) == 0 {
		palColors = color.Palette{color.NRGBA{}}
	}
	pal.Palette = palColors
	return pal, nil
}

// encodeGray1PNGDataURI 将PixelGray1 1-bit打包表面直接流式编码为紧凑1-bit灰度PNG Data URI
// 入参: ctx 取消上下文, pngEnc 可复用PNG编码器, surf 1-bit像素表面
// 返回: string Data URI字符串, error 编码或取消错误
func encodeGray1PNGDataURI(ctx context.Context, pngEnc *gfxgo.PNGEncoder, surf *gfxgo.Surface) (string, error) {
	bits, stride, inv := surf.Packed1Bit()
	if bits == nil {
		return "", nil
	}
	var out bytes.Buffer
	out.WriteString("data:image/png;base64,")
	b64 := base64.NewEncoder(base64.StdEncoding, svgCtxWriter{ctx: ctx, w: &out})
	se, err := gfxgo.NewPNGStreamEncoder(b64, gfxgo.PNGStreamOptions{
		Width:            surf.Width,
		Height:           surf.Height,
		ColorType:        gfxgo.PNGColorGray,
		BitDepth:         1,
		CompressionLevel: 1,
		Encoder:          pngEnc,
	})
	if err != nil {
		_ = b64.Close()
		return "", err
	}
	rowBytes := se.RowBytes()
	if !inv {
		if err := se.WritePackedRows(ctx, bits, stride, surf.Height); err != nil {
			_ = se.Close()
			_ = b64.Close()
			return "", err
		}
	} else {
		rowBuf := make([]byte, rowBytes)
		for y := range surf.Height {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					_ = se.Close()
					_ = b64.Close()
					return "", err
				}
			}
			srcRow := bits[y*stride : y*stride+rowBytes]
			for i := range rowBytes {
				rowBuf[i] = ^srcRow[i]
			}
			if err := se.WritePackedRows(ctx, rowBuf, rowBytes, 1); err != nil {
				_ = se.Close()
				_ = b64.Close()
				return "", err
			}
		}
	}
	if err := se.Close(); err != nil {
		_ = b64.Close()
		return "", err
	}
	if err := b64.Close(); err != nil {
		return "", err
	}
	return out.String(), nil
}

// encodeGray8PNGDataURI 将PixelGray8表面直接流式编码为8-bit灰度PNG Data URI
// 入参: ctx 取消上下文, pngEnc 可复用PNG编码器, surf 8-bit灰度表面
// 返回: string Data URI字符串, error 编码或取消错误
func encodeGray8PNGDataURI(ctx context.Context, pngEnc *gfxgo.PNGEncoder, surf *gfxgo.Surface) (string, error) {
	var out bytes.Buffer
	out.WriteString("data:image/png;base64,")
	b64 := base64.NewEncoder(base64.StdEncoding, svgCtxWriter{ctx: ctx, w: &out})
	se, err := gfxgo.NewPNGStreamEncoder(b64, gfxgo.PNGStreamOptions{
		Width:            surf.Width,
		Height:           surf.Height,
		ColorType:        gfxgo.PNGColorGray,
		BitDepth:         8,
		CompressionLevel: 1,
		Encoder:          pngEnc,
	})
	if err != nil {
		_ = b64.Close()
		return "", err
	}
	if err := se.WritePackedRows(ctx, surf.Data, surf.Stride, surf.Height); err != nil {
		_ = se.Close()
		_ = b64.Close()
		return "", err
	}
	if err := se.Close(); err != nil {
		_ = b64.Close()
		return "", err
	}
	if err := b64.Close(); err != nil {
		return "", err
	}
	return out.String(), nil
}

// encodeImagePNGDataURI 复用gfxgo.PNGEncoder将标准图像流式编码为base64 PNG Data URI并响应取消
// 入参: ctx 取消上下文, pngEnc 可复用PNG编码器, img 源图像, knownOpaque 是否已知全不透明
// 返回: string Data URI字符串, error 编码或取消错误
func encodeImagePNGDataURI(ctx context.Context, pngEnc *gfxgo.PNGEncoder, img image.Image, knownOpaque bool) (string, error) {
	if img == nil {
		return "", nil
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	var out bytes.Buffer
	out.WriteString("data:image/png;base64,")
	enc := base64.NewEncoder(base64.StdEncoding, svgCtxWriter{ctx: ctx, w: &out})
	if err := gfxgo.EncodePNGContext(ctx, enc, img, gfxgo.PNGEncodeOptions{
		CompressionLevel: 1,
		Encoder:          pngEnc,
		KnownOpaque:      knownOpaque,
	}); err != nil {
		_ = enc.Close()
		return "", err
	}
	if err := enc.Close(); err != nil {
		return "", err
	}
	return out.String(), nil
}

// Write 检查上下文取消后将编码块写入底层输出流
// 入参: p 待写字节切片
// 返回: int 已写字节数, error 写入或取消错误
func (c svgCtxWriter) Write(p []byte) (int, error) {
	if err := c.ctx.Err(); err != nil {
		return 0, err
	}
	return c.w.Write(p)
}

// normalize 归整合并选项并补齐自动模式默认阈值
// 返回: PathMergeOptions 归整后的配置
func (o PathMergeOptions) normalize() PathMergeOptions {
	if o.Mode != PathMergeAuto {
		return PathMergeOptions{Mode: o.Mode}
	}
	out := PathMergeOptions{
		Mode:      PathMergeAuto,
		MaxExtent: o.MaxExtent,
		MaxOps:    o.MaxOps,
		MaxBytes:  o.MaxBytes,
	}
	if out.MaxExtent <= 0 {
		out.MaxExtent = 16
	}
	if out.MaxOps <= 0 {
		out.MaxOps = 160
	}
	if out.MaxBytes <= 0 {
		out.MaxBytes = 2048
	}
	return out
}

// Fill 在复杂度预扫描中为空操作
// 入参: path 路径, rule 填充规则, matrix 变换矩阵, paint 着色器
// 返回: error 恒为nil
func (s *layerComplexityScanner) Fill(_ gfxgo.Path, _ gfxgo.FillRule, _ gfxgo.Matrix, _ gfxgo.Paint) error {
	return nil
}

// Stroke 在复杂度预扫描中为空操作
// 入参: path 路径, style 描边样式, matrix 变换矩阵, paint 着色器
// 返回: error 恒为nil
func (s *layerComplexityScanner) Stroke(_ gfxgo.Path, _ gfxgo.StrokeStyle, _ gfxgo.Matrix, _ gfxgo.Paint) error {
	return nil
}

// DrawGlyphRun 在复杂度预扫描中为空操作，避免触发字形轮廓展开
// 入参: run 定位字形序列, matrix 变换矩阵, paint 着色器
// 返回: error 恒为nil
func (s *layerComplexityScanner) DrawGlyphRun(_ gfxgo.GlyphRun, _ gfxgo.Matrix, _ gfxgo.Paint) error {
	return nil
}

// DrawImage 在复杂度预扫描中为空操作
// 入参: surface 像素表面, dst 目标矩形, matrix 变换矩阵, filter 重采样模式, opacity 透明度
// 返回: error 恒为nil
func (s *layerComplexityScanner) DrawImage(_ *gfxgo.Surface, _ gfxgo.Rect, _ gfxgo.Matrix, _ gfxgo.FilterMode, _ float32) error {
	return nil
}

// DrawMask 在复杂度预扫描中为空操作
// 入参: mask 掩码表面, dst 目标矩形, matrix 变换矩阵, filter 重采样模式, paint 着色器
// 返回: error 恒为nil
func (s *layerComplexityScanner) DrawMask(_ *gfxgo.Surface, _ gfxgo.Rect, _ gfxgo.Matrix, _ gfxgo.FilterMode, _ gfxgo.Paint) error {
	return nil
}

// DrawScene 递归扫描嵌套子场景内的图层复杂度
// 入参: sub 子场景, matrix 局部矩阵, opacity 透明度
// 返回: error 取消错误
func (s *layerComplexityScanner) DrawScene(sub *gfxgo.Scene, _ gfxgo.Matrix, _ float32) error {
	if sub == nil || sub.Empty() {
		return nil
	}
	return sub.Play(s.ctx, s)
}

// PushLayer 记录图层序号并检测依赖父背景的复杂图层归属范围
// 入参: spec 图层规格, matrix 图层矩阵
// 返回: error 恒为nil
func (s *layerComplexityScanner) PushLayer(spec gfxgo.LayerSpec, _ gfxgo.Matrix) error {
	seq := s.nextSeq
	s.nextSeq++
	isIso := spec.Isolated && !layerNeedsBackdrop(spec)
	if layerNeedsBackdrop(spec) {
		found := -1
		for i := len(s.stack) - 1; i >= 0; i-- {
			if s.stack[i].isolated {
				found = s.stack[i].seq
				break
			}
		}
		if found >= 0 {
			if s.captureLayers == nil {
				s.captureLayers = make(map[int]bool)
			}
			s.captureLayers[found] = true
		} else {
			s.rootBackdrop = true
		}
	}
	s.stack = append(s.stack, layerScanEntry{seq: seq, isolated: isIso})
	return nil
}

// PopLayer 弹出复杂度预扫描图层栈顶
// 返回: error 恒为nil
func (s *layerComplexityScanner) PopLayer() error {
	if len(s.stack) > 0 {
		s.stack = s.stack[:len(s.stack)-1]
	}
	return nil
}

// PushTag 在复杂度预扫描中为空操作
// 入参: tag 语义标签
// 返回: error 恒为nil
func (s *layerComplexityScanner) PushTag(_ gfxgo.Tag) error {
	return nil
}

// PopTag 在复杂度预扫描中为空操作
// 返回: error 恒为nil
func (s *layerComplexityScanner) PopTag() error {
	return nil
}

// Fill 输出矢量路径填充元素，支持合并纯色路径并对不可原生表达着色器执行局部光栅回退
// 入参: path 路径, rule 填充规则, matrix 变换矩阵, paint 着色器
// 返回: error 导出或取消错误
func (e *encoder) Fill(path gfxgo.Path, rule gfxgo.FillRule, matrix gfxgo.Matrix, paint gfxgo.Paint) error {
	if err := e.ctx.Err(); err != nil {
		return err
	}
	if e.hiddenDepth > 0 || path.Empty() {
		return nil
	}
	totalMat := mulNormMatrix(e.rootMat, matrix)
	if e.captureDepth > 0 {
		e.captureRec.SetMatrix(totalMat)
		e.captureRec.Fill(path, rule, paint)
		return nil
	}
	if needsRasterFallback(paint, totalMat) {
		return e.rasterizeFillFallback(path, rule, totalMat, paint)
	}
	fillAttr, opacity, ok, err := e.resolvePaint(paint, totalMat)
	if err != nil {
		return err
	}
	if !ok {
		return e.rasterizeFillFallback(path, rule, totalMat, paint)
	}
	if fillAttr == "" {
		return nil
	}
	return e.emitFillPath(path, rule, totalMat, paint.Kind == gfxgo.PaintSolid, fillAttr, opacity)
}

// Stroke 输出矢量路径描边元素，非等比变换或特殊对齐线帽自动展开为轮廓，复杂着色器走局部光栅回退
// 入参: path 路径, style 描边样式, matrix 变换矩阵, paint 着色器
// 返回: error 导出或取消错误
func (e *encoder) Stroke(path gfxgo.Path, style gfxgo.StrokeStyle, matrix gfxgo.Matrix, paint gfxgo.Paint) error {
	if err := e.ctx.Err(); err != nil {
		return err
	}
	if e.hiddenDepth > 0 || path.Empty() {
		return nil
	}
	totalMat := mulNormMatrix(e.rootMat, matrix)
	if e.captureDepth > 0 {
		e.captureRec.SetMatrix(totalMat)
		e.captureRec.Stroke(path, style, paint)
		return nil
	}
	uniform := isUniformMatrix(totalMat)
	needExpand := style.Align != gfxgo.AlignCenter || style.StartCap != nil || style.EndCap != nil || style.DashCap != nil || (!style.PenMatrix.IsZero() && !style.PenMatrix.IsIdentity()) || (!style.Hairline && !uniform)
	if needExpand {
		if style.Hairline {
			devPath := path.Transform(totalMat)
			devStyle := style
			devStyle.Width = max(style.Width, 1)
			devStyle.Hairline = false
			devStyle.PenMatrix = gfxgo.Matrix{}
			outlined, err := gfxgo.StrokePath(devPath, devStyle)
			if err != nil {
				return err
			}
			if outlined.Empty() {
				return nil
			}
			if needsRasterFallback(paint, totalMat) {
				return e.rasterizeStrokeFallback(path, style, totalMat, paint, outlined.Bounds())
			}
			fillAttr, opacity, ok, err := e.resolvePaint(paint, totalMat)
			if err != nil {
				return err
			}
			if !ok {
				return e.rasterizeStrokeFallback(path, style, totalMat, paint, outlined.Bounds())
			}
			if fillAttr == "" {
				return nil
			}
			return e.emitFillPath(outlined, gfxgo.FillNonZero, gfxgo.Identity(), paint.Kind == gfxgo.PaintSolid, fillAttr, opacity)
		}
		outlined, err := gfxgo.StrokePath(path, style)
		if err != nil {
			return err
		}
		return e.Fill(outlined, gfxgo.FillNonZero, matrix, paint)
	}
	devPath := path
	if !totalMat.IsIdentity() {
		devPath = path.Transform(totalMat)
		if devPath.Empty() {
			return nil
		}
	}
	if needsRasterFallback(paint, totalMat) {
		return e.rasterizeStrokeFallback(path, style, totalMat, paint, e.estimateStrokeBounds(devPath, style, totalMat))
	}
	strokeAttr, opacity, ok, err := e.resolvePaint(paint, totalMat)
	if err != nil {
		return err
	}
	if !ok {
		return e.rasterizeStrokeFallback(path, style, totalMat, paint, e.estimateStrokeBounds(devPath, style, totalMat))
	}
	if strokeAttr == "" {
		return nil
	}
	e.flushPendingFill()
	d := e.encodePathBytes(devPath)
	if len(d) == 0 {
		return nil
	}
	scale := 1.0
	if !totalMat.IsIdentity() {
		p := totalMat.AffineParams()
		scale = math.Hypot(p[0], p[1])
		if scale <= 0 {
			scale = 1
		}
	}
	strokeW := style.Width
	if !style.Hairline {
		strokeW *= scale
	} else if strokeW <= 0 {
		strokeW = 1
	}
	e.body.WriteString(`<path d="`)
	e.body.Write(d)
	e.body.WriteString(`" fill="none" stroke="`)
	e.body.WriteString(strokeAttr)
	e.body.WriteString(`" stroke-width="`)
	e.writeNum(&e.body, strokeW)
	e.body.WriteByte('"')
	if opacity < 1-1e-4 {
		e.body.WriteString(` stroke-opacity="`)
		e.writeNum(&e.body, float64(opacity))
		e.body.WriteByte('"')
	}
	if style.Hairline {
		e.body.WriteString(` vector-effect="non-scaling-stroke"`)
	}
	switch style.Cap {
	case gfxgo.CapRound:
		e.body.WriteString(` stroke-linecap="round"`)
	case gfxgo.CapSquare:
		e.body.WriteString(` stroke-linecap="square"`)
	}
	switch style.Join {
	case gfxgo.JoinRound:
		e.body.WriteString(` stroke-linejoin="round"`)
	case gfxgo.JoinBevel:
		e.body.WriteString(` stroke-linejoin="bevel"`)
	case gfxgo.JoinMiterClip:
		e.body.WriteString(` stroke-linejoin="miter-clip"`)
	case gfxgo.JoinArcs:
		e.body.WriteString(` stroke-linejoin="arcs"`)
	}
	if style.MiterLimit != nil && *style.MiterLimit > 0 && math.Abs(*style.MiterLimit-4) > 1e-4 {
		e.body.WriteString(` stroke-miterlimit="`)
		e.writeNum(&e.body, *style.MiterLimit)
		e.body.WriteByte('"')
	}
	if len(style.Dashes) > 0 {
		dashScale := scale
		if style.Hairline {
			dashScale = 1
		}
		e.body.WriteString(` stroke-dasharray="`)
		for i, v := range style.Dashes {
			if i > 0 {
				e.body.WriteByte(' ')
			}
			e.writeNum(&e.body, v*dashScale)
		}
		e.body.WriteByte('"')
		if math.Abs(style.DashOffset*dashScale) > 1e-6 {
			e.body.WriteString(` stroke-dashoffset="`)
			e.writeNum(&e.body, style.DashOffset*dashScale)
			e.body.WriteByte('"')
		}
	}
	e.body.WriteString(`/>`)
	return nil
}

// DrawGlyphRun 按字形编号与自然轮廓在defs去重复用字形路径定义，以use元素高精度紧凑输出定位字形序列
// 入参: run 定位字形序列, matrix 局部变换, paint 填充着色器
// 返回: error 导出或取消错误
func (e *encoder) DrawGlyphRun(run gfxgo.GlyphRun, matrix gfxgo.Matrix, paint gfxgo.Paint) error {
	if err := e.ctx.Err(); err != nil {
		return err
	}
	if e.hiddenDepth > 0 || len(run.Glyphs) == 0 || run.Outline == nil {
		return nil
	}
	fm := run.FontMatrix
	if fm.IsZero() {
		fm = gfxgo.Identity()
	}
	totalMat := mulNormMatrix(e.rootMat, matrix)
	if e.captureDepth > 0 {
		e.captureRec.SetMatrix(totalMat)
		e.captureRec.DrawGlyphRun(run, paint)
		return nil
	}
	expandToFill := func() error {
		var pb gfxgo.PathBuilder
		for i, g := range run.Glyphs {
			if i&255 == 0 {
				if err := e.ctx.Err(); err != nil {
					return err
				}
			}
			p, ok := run.Outline(g.GID)
			if !ok || p.Empty() {
				continue
			}
			pb.AddPath(p, gfxgo.Translate(g.X, g.Y).Mul(fm))
		}
		return e.Fill(pb.Build(), run.Rule, matrix, paint)
	}
	if paint.Kind != gfxgo.PaintSolid || !totalMat.IsAffine() || !fm.IsAffine() || needsRasterFallback(paint, totalMat) {
		return expandToFill()
	}
	invBase, invOK := fm.Invert()
	if !invOK {
		return expandToFill()
	}
	groupMat := totalMat.Mul(fm)
	fillAttr, opacity, ok, err := e.resolvePaint(paint, gfxgo.Identity())
	if err != nil {
		return err
	}
	if !ok {
		return expandToFill()
	}
	if fillAttr == "" {
		return nil
	}
	e.flushPendingFill()
	usePrec := max(e.prec, 3)
	if gScale := groupMat.MaxScale(); gScale > 1 {
		usePrec = min(max(e.prec+int(math.Ceil(math.Log10(gScale)))+1, 3), 9)
	}
	invP := invBase.AffineParams()
	opened := false
	for i, g := range run.Glyphs {
		if i&255 == 0 {
			if err := e.ctx.Err(); err != nil {
				return err
			}
		}
		var gidStr string
		if run.FontID != 0 {
			key := svgGlyphKey{fontID: run.FontID, gid: g.GID}
			var exists bool
			gidStr, exists = e.defs.glyphIDs[key]
			if !exists {
				gidStr = e.registerGlyphDef(run.Outline, g.GID)
				e.defs.glyphIDs[key] = gidStr
			}
		} else {
			gidStr = e.registerGlyphDef(run.Outline, g.GID)
		}
		if gidStr == "" {
			continue
		}
		if !opened {
			e.body.WriteString(`<g fill="`)
			e.body.WriteString(fillAttr)
			e.body.WriteByte('"')
			if opacity < 1-1e-4 {
				e.body.WriteString(` fill-opacity="`)
				e.writeNum(&e.body, float64(opacity))
				e.body.WriteByte('"')
			}
			if run.Rule == gfxgo.FillEvenOdd {
				e.body.WriteString(` fill-rule="evenodd"`)
			}
			e.writeTransformAttr(&e.body, groupMat)
			e.body.WriteByte('>')
			opened = true
		}
		ux := invP[0]*g.X + invP[2]*g.Y
		uy := invP[1]*g.X + invP[3]*g.Y
		e.body.WriteString(`<use href="#`)
		e.body.WriteString(gidStr)
		e.body.WriteByte('"')
		if math.Abs(ux) >= 1e-9 {
			e.body.WriteString(` x="`)
			e.writeNumPrec(&e.body, ux, usePrec)
			e.body.WriteByte('"')
		}
		if math.Abs(uy) >= 1e-9 {
			e.body.WriteString(` y="`)
			e.writeNumPrec(&e.body, uy, usePrec)
			e.body.WriteByte('"')
		}
		e.body.WriteString(`/>`)
	}
	if opened {
		e.body.WriteString(`</g>`)
	}
	return nil
}

// DrawImage 输出SVG 2图像元素，按Surface.ID缓存Data URI并支持紧凑1-bit/灰度PNG编码
// 入参: surface 图像表面, dst 目标区域, matrix 变换矩阵, filter 重采样模式, opacity 透明度
// 返回: error 导出或取消错误
func (e *encoder) DrawImage(surface *gfxgo.Surface, dst gfxgo.Rect, matrix gfxgo.Matrix, filter gfxgo.FilterMode, opacity float32) error {
	if err := e.ctx.Err(); err != nil {
		return err
	}
	if e.hiddenDepth > 0 || surface == nil || surface.Width <= 0 || surface.Height <= 0 || dst.Empty() || opacity <= 0 {
		return nil
	}
	totalMat := mulNormMatrix(e.rootMat, matrix)
	if e.captureDepth > 0 {
		e.captureRec.SetMatrix(totalMat)
		e.captureRec.DrawImage(surface, dst, filter, opacity)
		return nil
	}
	if !totalMat.IsAffine() {
		rec := gfxgo.NewRecorder()
		rec.SetMatrix(totalMat)
		rec.DrawImage(surface, dst, filter, opacity)
		return e.rasterizeSceneFallback(rec.Finish(), dst.Transform(totalMat), false, nil)
	}
	e.flushPendingFill()
	href, err := e.surfaceHref(surface)
	if err != nil || href == "" {
		return err
	}
	e.emitImageElement(href, dst, totalMat, filter, opacity)
	return nil
}

// DrawMask 导出Alpha掩码染色图像，纯色掩码采用紧凑调色板PNG编码，复杂着色器走局部光栅回退
// 入参: mask 掩码表面, dst 目标区域, matrix 变换矩阵, filter 重采样模式, paint 填充着色器
// 返回: error 导出或取消错误
func (e *encoder) DrawMask(mask *gfxgo.Surface, dst gfxgo.Rect, matrix gfxgo.Matrix, filter gfxgo.FilterMode, paint gfxgo.Paint) error {
	if err := e.ctx.Err(); err != nil {
		return err
	}
	if e.hiddenDepth > 0 || mask == nil || mask.Width <= 0 || mask.Height <= 0 || dst.Empty() {
		return nil
	}
	totalMat := mulNormMatrix(e.rootMat, matrix)
	if e.captureDepth > 0 {
		e.captureRec.SetMatrix(totalMat)
		e.captureRec.DrawMask(mask, dst, filter, paint)
		return nil
	}
	if !totalMat.IsAffine() {
		rec := gfxgo.NewRecorder()
		rec.SetMatrix(totalMat)
		rec.DrawMask(mask, dst, filter, paint)
		return e.rasterizeSceneFallback(rec.Finish(), dst.Transform(totalMat), false, nil)
	}
	if paint.Kind == gfxgo.PaintSolid && e.opts.ImageHref == nil {
		if paint.Color.A <= 0 {
			return nil
		}
		e.flushPendingFill()
		r8 := clampByte01(paint.Color.R)
		g8 := clampByte01(paint.Color.G)
		b8 := clampByte01(paint.Color.B)
		a8 := clampByte01(paint.Color.A)
		key := svgMaskKey{id: mask.ID, rgba: uint32(r8)<<24 | uint32(g8)<<16 | uint32(b8)<<8 | uint32(a8)}
		uri := ""
		if mask.ID != 0 {
			uri = e.defs.maskURIs[key]
		}
		if uri == "" {
			maskImg, err := buildCompactMaskImage(e.ctx, mask, r8, g8, b8, float64(a8)/255.0)
			if err != nil {
				return err
			}
			uri, err = encodeImagePNGDataURI(e.ctx, e.ensurePNGEncoder(), maskImg, false)
			if err != nil {
				return err
			}
			if mask.ID != 0 {
				e.defs.maskURIs[key] = uri
			}
		}
		e.emitImageElement(uri, dst, totalMat, filter, 1)
		return nil
	}
	if needsRasterFallback(paint, totalMat) {
		rec := gfxgo.NewRecorder()
		rec.SetMatrix(totalMat)
		rec.DrawMask(mask, dst, filter, paint)
		return e.rasterizeSceneFallback(rec.Finish(), dst.Transform(totalMat), false, nil)
	}
	fillAttr, opacity, ok, err := e.resolvePaint(paint, gfxgo.Identity())
	if err != nil {
		return err
	}
	if !ok {
		rec := gfxgo.NewRecorder()
		rec.SetMatrix(totalMat)
		rec.DrawMask(mask, dst, filter, paint)
		return e.rasterizeSceneFallback(rec.Finish(), dst.Transform(totalMat), false, nil)
	}
	if fillAttr == "" {
		return nil
	}
	e.flushPendingFill()
	href, err := e.surfaceHref(mask)
	if err != nil || href == "" {
		return err
	}
	var maskBody bytes.Buffer
	maskBody.WriteString(`" maskUnits="userSpaceOnUse" x="`)
	e.writeNum(&maskBody, dst.Min.X)
	maskBody.WriteString(`" y="`)
	e.writeNum(&maskBody, dst.Min.Y)
	maskBody.WriteString(`" width="`)
	e.writeNum(&maskBody, dst.Width())
	maskBody.WriteString(`" height="`)
	e.writeNum(&maskBody, dst.Height())
	maskBody.WriteString(`" style="mask-type:alpha"><image x="`)
	e.writeNum(&maskBody, dst.Min.X)
	maskBody.WriteString(`" y="`)
	e.writeNum(&maskBody, dst.Min.Y)
	maskBody.WriteString(`" width="`)
	e.writeNum(&maskBody, dst.Width())
	maskBody.WriteString(`" height="`)
	e.writeNum(&maskBody, dst.Height())
	maskBody.WriteString(`" preserveAspectRatio="none" href="`)
	maskBody.WriteString(xmlEscaper.Replace(href))
	maskBody.WriteByte('"')
	if filter == gfxgo.FilterNearest {
		maskBody.WriteString(` image-rendering="pixelated"`)
	}
	maskBody.WriteString(`/></mask>`)
	maskID := e.registerDef(`<mask id="`, maskBody.String())
	e.body.WriteString(`<rect x="`)
	e.writeNum(&e.body, dst.Min.X)
	e.body.WriteString(`" y="`)
	e.writeNum(&e.body, dst.Min.Y)
	e.body.WriteString(`" width="`)
	e.writeNum(&e.body, dst.Width())
	e.body.WriteString(`" height="`)
	e.writeNum(&e.body, dst.Height())
	e.body.WriteString(`" fill="`)
	e.body.WriteString(fillAttr)
	e.body.WriteString(`" mask="url(#`)
	e.body.WriteString(maskID)
	e.body.WriteString(`)"`)
	if opacity < 1-1e-4 {
		e.body.WriteString(` fill-opacity="`)
		e.writeNum(&e.body, float64(opacity))
		e.body.WriteByte('"')
	}
	e.writeTransformAttr(&e.body, totalMat)
	e.body.WriteString(`/>`)
	return nil
}

// DrawScene 递归叠加根变换矩阵并回放嵌套子场景
// 入参: sub 子场景, matrix 局部变换, opacity 透明度
// 返回: error 导出或取消错误
func (e *encoder) DrawScene(sub *gfxgo.Scene, matrix gfxgo.Matrix, opacity float32) error {
	if err := e.ctx.Err(); err != nil {
		return err
	}
	if sub == nil || sub.Empty() {
		return nil
	}
	if opacity <= 0 {
		e.hiddenDepth++
		err := sub.Play(e.ctx, e)
		e.hiddenDepth--
		return err
	}
	if e.hiddenDepth > 0 {
		return sub.Play(e.ctx, e)
	}
	prevRoot := e.rootMat
	e.rootMat = mulNormMatrix(prevRoot, matrix)
	if e.captureDepth > 0 {
		opened := opacity < 1-1e-4
		if opened {
			e.captureRec.SetMatrix(gfxgo.Identity())
			e.captureRec.PushLayer(gfxgo.LayerSpec{Opacity: new(opacity), Isolated: true})
		}
		err := sub.Play(e.ctx, e)
		if opened {
			e.captureRec.PopLayer()
		}
		e.rootMat = prevRoot
		return err
	}
	e.flushPendingFill()
	baseFrames := len(e.frames)
	opened := opacity < 1-1e-4
	if opened {
		e.body.WriteString(`<g opacity="`)
		e.writeNum(&e.body, float64(opacity))
		e.body.WriteString(`">`)
	}
	err := sub.Play(e.ctx, e)
	e.flushPendingFill()
	e.closeFramesTo(baseFrames)
	if opened {
		e.body.WriteString(`</g>`)
	}
	e.rootMat = prevRoot
	return err
}

// PushLayer 开启SVG合成图层（裁剪、Bounds、软蒙版、透明度、混合模式及复杂图层安全局部光栅回退）
// 入参: spec 图层配置, matrix 图层矩阵
// 返回: error 导出或取消错误
func (e *encoder) PushLayer(spec gfxgo.LayerSpec, matrix gfxgo.Matrix) error {
	if err := e.ctx.Err(); err != nil {
		return err
	}
	seq := e.layerSeq
	e.layerSeq++
	if e.hiddenDepth > 0 {
		e.hiddenDepth++
		e.frames = append(e.frames, containerFrame{kind: frameLayer, hidden: true})
		return nil
	}
	totalMat := mulNormMatrix(e.rootMat, matrix)
	if e.captureDepth > 0 {
		fm := e.recordCaptureFilter(spec.Filter)
		e.captureRec.SetMatrix(totalMat)
		e.captureRec.PushLayer(spec)
		e.captureDepth++
		e.frames = append(e.frames, containerFrame{kind: frameLayer, capture: true, filterMargin: fm})
		return nil
	}
	if layerNeedsRaster(spec) || e.captureLayers[seq] {
		e.flushPendingFill()
		outerBlend := svgBlendName(spec.Blend)
		innerSpec := spec
		if outerBlend != "" {
			innerSpec.Blend = gfxgo.BlendNormal
		}
		rec := gfxgo.NewRecorder()
		rec.SetMatrix(totalMat)
		rec.PushLayer(innerSpec)
		e.captureRec = rec
		e.captureSpec = innerSpec
		e.captureMat = totalMat
		e.captureBlend = outerBlend
		e.captureFilterCur = 0
		e.captureFilterMax = 0
		e.captureGlobalFilter = false
		fm := e.recordCaptureFilter(innerSpec.Filter)
		e.captureDepth = 1
		e.frames = append(e.frames, containerFrame{kind: frameLayer, capture: true, captureRoot: true, filterMargin: fm})
		return nil
	}
	e.flushPendingFill()
	if spec.Opacity != nil && *spec.Opacity <= 0 {
		e.hiddenDepth++
		e.frames = append(e.frames, containerFrame{kind: frameLayer, hidden: true})
		return nil
	}
	var boundsClipID string
	var clipID string
	var clipBounds gfxgo.Rect
	hasClipBounds := false
	if spec.Bounds != nil {
		if spec.Bounds.Empty() {
			e.hiddenDepth++
			e.frames = append(e.frames, containerFrame{kind: frameLayer, hidden: true})
			return nil
		}
		var bp gfxgo.PathBuilder
		bp.AddRect(*spec.Bounds)
		var bb gfxgo.Rect
		boundsClipID, bb = e.defineClipPath(bp.Build(), gfxgo.FillNonZero, totalMat)
		if boundsClipID == "" {
			e.hiddenDepth++
			e.frames = append(e.frames, containerFrame{kind: frameLayer, hidden: true})
			return nil
		}
		clipBounds = bb
		hasClipBounds = true
	}
	if !spec.Clip.Empty() {
		var cb gfxgo.Rect
		clipID, cb = e.defineClipPath(spec.Clip, spec.ClipRule, totalMat)
		if clipID == "" {
			e.hiddenDepth++
			e.frames = append(e.frames, containerFrame{kind: frameLayer, hidden: true})
			return nil
		}
		if hasClipBounds {
			clipBounds = clipBounds.Intersect(cb)
			if clipBounds.Empty() {
				e.hiddenDepth++
				e.frames = append(e.frames, containerFrame{kind: frameLayer, hidden: true})
				return nil
			}
		} else {
			clipBounds = cb
			hasClipBounds = true
		}
	}
	if vp := e.viewportRect(); !vp.Empty() && hasClipBounds && clipBounds.Intersect(vp).Empty() {
		e.hiddenDepth++
		e.frames = append(e.frames, containerFrame{kind: frameLayer, hidden: true})
		return nil
	}
	var outerAttrs bytes.Buffer
	var innerClipID string
	if boundsClipID != "" && clipID != "" {
		outerAttrs.WriteString(` clip-path="url(#`)
		outerAttrs.WriteString(boundsClipID)
		outerAttrs.WriteString(`)"`)
		innerClipID = clipID
	} else if clipID != "" {
		outerAttrs.WriteString(` clip-path="url(#`)
		outerAttrs.WriteString(clipID)
		outerAttrs.WriteString(`)"`)
	} else if boundsClipID != "" {
		outerAttrs.WriteString(` clip-path="url(#`)
		outerAttrs.WriteString(boundsClipID)
		outerAttrs.WriteString(`)"`)
	}
	if spec.Opacity != nil && *spec.Opacity < 1-1e-4 {
		outerAttrs.WriteString(` opacity="`)
		e.writeNum(&outerAttrs, max(0, min(1, float64(*spec.Opacity))))
		outerAttrs.WriteByte('"')
	}
	if blend := svgBlendName(spec.Blend); blend != "" {
		outerAttrs.WriteString(` style="mix-blend-mode:`)
		outerAttrs.WriteString(blend)
		if spec.Isolated {
			outerAttrs.WriteString(`;isolation:isolate`)
		}
		outerAttrs.WriteByte('"')
	} else if spec.Isolated {
		outerAttrs.WriteString(` style="isolation:isolate"`)
	}
	if spec.Mask != nil {
		maskID, invisible, err := e.defineSoftMask(spec.Mask, totalMat, clipBounds)
		if err != nil {
			return err
		}
		if invisible {
			e.hiddenDepth++
			e.frames = append(e.frames, containerFrame{kind: frameLayer, hidden: true})
			return nil
		}
		if maskID != "" {
			outerAttrs.WriteString(` mask="url(#`)
			outerAttrs.WriteString(maskID)
			outerAttrs.WriteString(`)"`)
		}
	}
	if innerClipID == "" && outerAttrs.Len() == 0 {
		e.frames = append(e.frames, containerFrame{kind: frameLayer})
		return nil
	}
	var openBuf bytes.Buffer
	closeStr := `</g>`
	openBuf.WriteString(`<g`)
	openBuf.Write(outerAttrs.Bytes())
	openBuf.WriteByte('>')
	if innerClipID != "" {
		openBuf.WriteString(`<g clip-path="url(#`)
		openBuf.WriteString(innerClipID)
		openBuf.WriteString(`)">`)
		closeStr = `</g></g>`
	}
	openStr := openBuf.String()
	e.body.WriteString(openStr)
	e.frames = append(e.frames, containerFrame{
		kind:      frameLayer,
		openXML:   openStr,
		reopenXML: openStr,
		closeXML:  closeStr,
	})
	return nil
}

// PopLayer 安全关闭最近开启的SVG图层分组，交错嵌套时自动拆分与重开内层容器保持XML严格良构
// 返回: error 导出错误
func (e *encoder) PopLayer() error {
	return e.popFrame(frameLayer)
}

// PushTag 输出安全合法的SVG语义分组元素，隐藏图层内延迟丢弃且不占用ID集合，防止与defs内部ID碰撞
// 入参: tag 标签信息
// 返回: error 导出或取消错误
func (e *encoder) PushTag(tag gfxgo.Tag) error {
	if err := e.ctx.Err(); err != nil {
		return err
	}
	if e.hiddenDepth > 0 {
		e.frames = append(e.frames, containerFrame{kind: frameTag, deferred: true})
		return nil
	}
	if e.captureDepth == 0 {
		e.flushPendingFill()
	}
	rawID := tag.ID
	if rawID == "" {
		rawID = tag.Attrs["id"]
	}
	validID := ""
	if validXMLNCName(rawID) {
		if _, used := e.defs.usedIDs[rawID]; !used {
			e.defs.usedIDs[rawID] = struct{}{}
			validID = rawID
		}
	}
	elem := "g"
	dataTag := ""
	if tag.Name == "a" {
		elem = "a"
	} else if tag.Name != "" && tag.Name != "g" {
		dataTag = tag.Name
	}
	var restAttrs bytes.Buffer
	if dataTag != "" {
		restAttrs.WriteString(` data-tag="`)
		restAttrs.WriteString(xmlEscaper.Replace(dataTag))
		restAttrs.WriteByte('"')
	}
	for _, k := range slices.Sorted(maps.Keys(tag.Attrs)) {
		if k == "id" || !validXMLAttrName(k) {
			continue
		}
		if k == "data-tag" && dataTag != "" {
			continue
		}
		restAttrs.WriteByte(' ')
		restAttrs.WriteString(k)
		restAttrs.WriteString(`="`)
		restAttrs.WriteString(xmlEscaper.Replace(tag.Attrs[k]))
		restAttrs.WriteByte('"')
	}
	if tag.Name == "" && validID == "" && restAttrs.Len() == 0 {
		e.frames = append(e.frames, containerFrame{kind: frameTag, deferred: e.captureDepth > 0})
		return nil
	}
	var openBuf, reopenBuf bytes.Buffer
	openBuf.WriteByte('<')
	openBuf.WriteString(elem)
	if validID != "" {
		openBuf.WriteString(` id="`)
		openBuf.WriteString(validID)
		openBuf.WriteByte('"')
	}
	openBuf.Write(restAttrs.Bytes())
	openBuf.WriteByte('>')
	reopenBuf.WriteByte('<')
	reopenBuf.WriteString(elem)
	reopenBuf.Write(restAttrs.Bytes())
	reopenBuf.WriteByte('>')
	openStr := openBuf.String()
	reopenStr := reopenBuf.String()
	closeStr := `</` + elem + `>`
	deferred := e.captureDepth > 0
	if !deferred {
		e.body.WriteString(openStr)
	}
	e.frames = append(e.frames, containerFrame{
		kind:      frameTag,
		openXML:   openStr,
		reopenXML: reopenStr,
		closeXML:  closeStr,
		deferred:  deferred,
	})
	return nil
}

// PopTag 安全关闭最近开启的语义分组，交错嵌套时自动拆分与重开内层容器保持XML严格良构
// 返回: error 导出错误
func (e *encoder) PopTag() error {
	return e.popFrame(frameTag)
}

// viewportRect 返回当前编码器有效设备视口矩形（支持负坐标子视口）
// 返回: gfxgo.Rect 视口矩形
func (e *encoder) viewportRect() gfxgo.Rect {
	if !e.viewport.Empty() {
		return e.viewport
	}
	if e.width > 0 && e.height > 0 {
		return gfxgo.RectXYWH(0, 0, e.width, e.height)
	}
	return gfxgo.Rect{}
}

// encodeScene 预扫描并编码完整场景（含可选背景色），遇不可隔离背景依赖层自动走整场安全光栅合成
// 入参: scene 源场景, bg 可选背景色
// 返回: error 导出或取消错误
func (e *encoder) encodeScene(scene *gfxgo.Scene, bg *gfxgo.Color) error {
	rootBackdrop, captureLayers, err := scanSceneComplexity(e.ctx, scene)
	if err != nil {
		return err
	}
	if rootBackdrop && scene != nil && !scene.Empty() {
		bounds := e.viewportRect()
		if bounds.Empty() {
			bounds = scene.Bounds()
			if !bounds.Empty() && !e.rootMat.IsIdentity() {
				bounds = bounds.Transform(e.rootMat)
			}
		}
		if !bounds.Empty() {
			return e.rasterizeSceneFallback(scene, bounds, true, bg)
		}
		return nil
	}
	if bg != nil && bg.A > 0 {
		vp := e.viewportRect()
		if !vp.Empty() {
			hex, a := formatHexColor(*bg)
			e.body.WriteString(`<rect`)
			if vp.Min.X != 0 {
				e.body.WriteString(` x="`)
				e.writeNum(&e.body, vp.Min.X)
				e.body.WriteByte('"')
			}
			if vp.Min.Y != 0 {
				e.body.WriteString(` y="`)
				e.writeNum(&e.body, vp.Min.Y)
				e.body.WriteByte('"')
			}
			e.body.WriteString(` width="`)
			e.writeNum(&e.body, vp.Width())
			e.body.WriteString(`" height="`)
			e.writeNum(&e.body, vp.Height())
			e.body.WriteString(`" fill="`)
			e.body.WriteString(hex)
			e.body.WriteByte('"')
			if a < 1-1e-4 {
				e.body.WriteString(` fill-opacity="`)
				e.writeNum(&e.body, float64(a))
				e.body.WriteByte('"')
			}
			e.body.WriteString(`/>`)
		}
	}
	if scene == nil {
		return nil
	}
	e.layerSeq = 0
	e.captureLayers = captureLayers
	if err := scene.Play(e.ctx, e); err != nil {
		return err
	}
	e.finishFragment()
	return nil
}

// emitFillPath 将已解析着色器的路径按合并策略或独立path元素写出
// 入参: path 源路径, rule 填充规则, totalMat 设备变换矩阵, isSolid 是否纯色, fillAttr fill属性值, opacity 附加透明度
// 返回: error 导出错误
func (e *encoder) emitFillPath(path gfxgo.Path, rule gfxgo.FillRule, totalMat gfxgo.Matrix, isSolid bool, fillAttr string, opacity float32) error {
	devPath := path
	if !totalMat.IsIdentity() {
		devPath = path.Transform(totalMat)
		if devPath.Empty() {
			return nil
		}
	}
	if e.merge.Mode != PathMergeOff && isSolid && rule == gfxgo.FillNonZero && opacity >= 1-1e-4 {
		if scale := quantScale(e.prec); scale > 0 {
			curves := devPath.ToCurves(math.Pow(10, -float64(e.prec)) * 0.5)
			if box, ops, ok := inspectCompactPath(curves, float64(scale)); ok {
				if e.merge.Mode == PathMergeFull {
					if e.hasPending && e.pendingFill != fillAttr {
						e.flushPendingFill()
					}
					if !e.hasPending {
						e.hasPending = true
						e.pendingFill = fillAttr
						e.pendingCursor = pathCursor{}
						e.pendingData = e.pendingData[:0]
					}
					e.pendingData = appendCompactPath(e.pendingData, curves, e.prec, scale, &e.pendingCursor)
					e.pendingOps += ops
					return nil
				}
				maxExt := int64(math.Round(e.merge.MaxExtent * float64(scale)))
				if e.hasPending && e.pendingFill == fillAttr {
					uMinX, uMinY := min(e.pendingBox.minX, box.minX), min(e.pendingBox.minY, box.minY)
					uMaxX, uMaxY := max(e.pendingBox.maxX, box.maxX), max(e.pendingBox.maxY, box.maxY)
					if uMaxX-uMinX <= maxExt && uMaxY-uMinY <= maxExt && e.pendingOps+ops <= e.merge.MaxOps && len(e.pendingData) < e.merge.MaxBytes {
						e.pendingBox = fixedBox{minX: uMinX, minY: uMinY, maxX: uMaxX, maxY: uMaxY}
						e.pendingData = appendCompactPath(e.pendingData, curves, e.prec, scale, &e.pendingCursor)
						e.pendingOps += ops
						return nil
					}
				}
				e.flushPendingFill()
				e.hasPending = true
				e.pendingFill = fillAttr
				e.pendingBox = box
				e.pendingOps = ops
				e.pendingCursor = pathCursor{}
				e.pendingData = appendCompactPath(e.pendingData[:0], curves, e.prec, scale, &e.pendingCursor)
				return nil
			}
		}
	}
	e.flushPendingFill()
	d := e.encodePathBytes(devPath)
	if len(d) == 0 {
		return nil
	}
	e.body.WriteString(`<path d="`)
	e.body.Write(d)
	e.body.WriteString(`" fill="`)
	e.body.WriteString(fillAttr)
	e.body.WriteByte('"')
	if opacity < 1-1e-4 {
		e.body.WriteString(` fill-opacity="`)
		e.writeNum(&e.body, float64(opacity))
		e.body.WriteByte('"')
	}
	if rule == gfxgo.FillEvenOdd {
		e.body.WriteString(` fill-rule="evenodd"`)
	}
	e.body.WriteString(`/>`)
	return nil
}

// recordCaptureFilter 累计捕获层及其嵌套子图层的局部滤镜边距或全局滤镜标记，避免阴影模糊被截断
// 入参: f 图层滤镜
// 返回: int 本层贡献的局部滤镜边距
func (e *encoder) recordCaptureFilter(f gfxgo.Filter) int {
	if f == nil {
		return 0
	}
	if lf, ok := f.(gfxgo.LocalFilter); ok && isZeroPreservingSVGFilter(f) {
		m := lf.FilterMargin()
		if m > 0 {
			e.captureFilterCur += m
			if e.captureFilterCur > e.captureFilterMax {
				e.captureFilterMax = e.captureFilterCur
			}
			return m
		}
		return 0
	}
	e.captureGlobalFilter = true
	return 0
}

// popFrame 从统一容器栈中安全弹出最近同类容器帧，交错弹出时逆序闭合上方容器并在移除后正序无重ID重开
// 入参: targetKind 待弹出容器类别
// 返回: error 局部光栅化或导出错误
func (e *encoder) popFrame(targetKind frameKind) error {
	idx := -1
	for i := len(e.frames) - 1; i >= 0; i-- {
		if e.frames[i].kind == targetKind {
			idx = i
			break
		}
	}
	if idx < 0 {
		return nil
	}
	target := e.frames[idx]
	if target.capture {
		if !target.captureRoot {
			if e.captureRec != nil {
				e.captureRec.PopLayer()
			}
			e.captureFilterCur = max(e.captureFilterCur-target.filterMargin, 0)
			e.captureDepth--
			copy(e.frames[idx:], e.frames[idx+1:])
			e.frames = e.frames[:len(e.frames)-1]
			return nil
		}
		if e.captureRec != nil {
			for e.captureDepth > 0 {
				e.captureRec.PopLayer()
				e.captureDepth--
			}
		} else {
			e.captureDepth = 0
		}
		copy(e.frames[idx:], e.frames[idx+1:])
		e.frames = e.frames[:len(e.frames)-1]
		write := idx
		for i := idx; i < len(e.frames); i++ {
			if !e.frames[i].capture {
				e.frames[write] = e.frames[i]
				write++
			}
		}
		e.frames = e.frames[:write]
		err := e.flushCaptureLayer()
		for i := idx; i < len(e.frames); i++ {
			if e.frames[i].deferred {
				if e.frames[i].openXML != "" {
					e.body.WriteString(e.frames[i].openXML)
				}
				e.frames[i].deferred = false
			}
		}
		return err
	}
	if target.deferred {
		copy(e.frames[idx:], e.frames[idx+1:])
		e.frames = e.frames[:len(e.frames)-1]
		return nil
	}
	if e.captureDepth == 0 {
		e.flushPendingFill()
	}
	for i := len(e.frames) - 1; i >= idx; i-- {
		if !e.frames[i].deferred && e.frames[i].closeXML != "" {
			e.body.WriteString(e.frames[i].closeXML)
		}
	}
	if target.hidden {
		e.hiddenDepth--
	}
	copy(e.frames[idx:], e.frames[idx+1:])
	e.frames = e.frames[:len(e.frames)-1]
	for i := idx; i < len(e.frames); i++ {
		if !e.frames[i].deferred && e.frames[i].reopenXML != "" {
			e.body.WriteString(e.frames[i].reopenXML)
		}
	}
	return nil
}

// closeFramesTo 逆序闭合统一容器栈至指定深度，防止子场景或文档收尾遗留未闭合XML标签
// 入参: base 目标栈深度
func (e *encoder) closeFramesTo(base int) {
	for len(e.frames) > base {
		top := e.frames[len(e.frames)-1]
		if top.capture {
			_ = e.popFrame(frameLayer)
			continue
		}
		e.frames = e.frames[:len(e.frames)-1]
		if top.hidden {
			e.hiddenDepth--
		}
		if !top.deferred && top.closeXML != "" {
			e.body.WriteString(top.closeXML)
		}
	}
}

// flushCaptureLayer 结束当前局部复杂图层捕获，按累计滤镜边距与裁剪边界安全光栅化并输出为SVG image元素
// 返回: error 光栅化或取消错误
func (e *encoder) flushCaptureLayer() error {
	rec := e.captureRec
	spec := e.captureSpec
	mat := e.captureMat
	blend := e.captureBlend
	filterMax := e.captureFilterMax
	globalFilter := e.captureGlobalFilter
	e.captureRec = nil
	e.captureSpec = gfxgo.LayerSpec{}
	e.captureMat = gfxgo.Matrix{}
	e.captureBlend = ""
	e.captureFilterCur = 0
	e.captureFilterMax = 0
	e.captureGlobalFilter = false
	if rec == nil {
		return nil
	}
	sub := rec.Finish()
	if sub == nil || sub.Empty() {
		return nil
	}
	bounds := sub.Bounds()
	if globalFilter {
		if vp := e.viewportRect(); !vp.Empty() {
			bounds = vp
		}
	} else if filterMax > 0 {
		scale := e.fallbackDPI / unitBaseDPI(e.opts.Unit)
		if !(scale > 0) || math.IsInf(scale, 0) {
			scale = 1
		}
		pad := max(float64(filterMax), float64(filterMax)/scale) + 1
		bounds = bounds.Expand(pad, pad)
	}
	if spec.Bounds != nil {
		if spec.Bounds.Empty() {
			return nil
		}
		bounds = bounds.Intersect(spec.Bounds.Transform(mat))
	}
	if !spec.Clip.Empty() {
		bounds = bounds.Intersect(spec.Clip.Bounds().Transform(mat))
	}
	bounds = e.clipBoundsToViewport(bounds)
	if bounds.Empty() {
		return nil
	}
	if blend != "" {
		e.flushPendingFill()
		e.body.WriteString(`<g style="mix-blend-mode:`)
		e.body.WriteString(blend)
		e.body.WriteString(`">`)
	}
	err := e.rasterizeSceneFallback(sub, bounds, false, nil)
	if blend != "" {
		e.flushPendingFill()
		e.body.WriteString(`</g>`)
	}
	return err
}

// subEncoder 创建共享文档级defs注册表、PNG编码器与资源缓存的子编码器
// 入参: rootMat 子编码器根矩阵, w 子视口宽, h 子视口高
// 返回: *encoder 子编码器
func (e *encoder) subEncoder(rootMat gfxgo.Matrix, w, h float64) *encoder {
	var vp gfxgo.Rect
	if w > 0 && h > 0 {
		vp = gfxgo.RectXYWH(0, 0, w, h)
	}
	return e.subEncoderRect(rootMat, vp)
}

// subEncoderRect 创建带任意起点视口矩形的子编码器，支持负坐标软蒙版无损回退
// 入参: rootMat 子编码器根矩阵, viewport 子视口矩形
// 返回: *encoder 子编码器
func (e *encoder) subEncoderRect(rootMat gfxgo.Matrix, viewport gfxgo.Rect) *encoder {
	if rootMat.IsZero() {
		rootMat = gfxgo.Identity()
	}
	return &encoder{
		ctx:         e.ctx,
		opts:        e.opts,
		rootMat:     rootMat,
		viewport:    viewport,
		width:       viewport.Width(),
		height:      viewport.Height(),
		prec:        e.prec,
		fallbackDPI: e.fallbackDPI,
		merge:       e.merge,
		defs:        e.defs,
	}
}

// ensurePNGEncoder 按需懒创建并复用文档级gfxgo.PNGEncoder
// 返回: *gfxgo.PNGEncoder 复用的PNG编码器
func (e *encoder) ensurePNGEncoder() *gfxgo.PNGEncoder {
	if e.defs.pngEnc == nil {
		e.defs.pngEnc = gfxgo.NewPNGEncoder()
	}
	return e.defs.pngEnc
}

// registerDef 按模板内容去重注册defs元素，长模板使用SHA-256键防大串驻留，自动跳过已占用ID防碰撞
// 入参: prefix 含id属性开头的标签前缀, suffix id引号之后至闭合标签的完整模板
// 返回: string 定义ID
func (e *encoder) registerDef(prefix, suffix string) string {
	var shortKey string
	var hashKey [32]byte
	useHash := len(suffix) > defHashKeyThreshold
	if useHash {
		h := sha256.New()
		_, _ = io.WriteString(h, prefix)
		_, _ = h.Write([]byte{0})
		_, _ = io.WriteString(h, suffix)
		h.Sum(hashKey[:0])
		if e.defs.largeIDs != nil {
			if id, ok := e.defs.largeIDs[hashKey]; ok {
				return id
			}
		}
	} else {
		shortKey = prefix + "\x00" + suffix
		if id, ok := e.defs.ids[shortKey]; ok {
			return id
		}
	}
	var id string
	for {
		e.defs.nextID++
		id = defIDPrefix + strconv.Itoa(e.defs.nextID)
		if _, used := e.defs.usedIDs[id]; !used {
			break
		}
	}
	e.defs.usedIDs[id] = struct{}{}
	if useHash {
		if e.defs.largeIDs == nil {
			e.defs.largeIDs = make(map[[32]byte]string)
		}
		e.defs.largeIDs[hashKey] = id
	} else {
		e.defs.ids[shortKey] = id
	}
	e.defs.buf.WriteString(prefix)
	e.defs.buf.WriteString(id)
	e.defs.buf.WriteString(suffix)
	return id
}

// registerGlyphDef 按轮廓回调以自然单位与自适应高精度编码字形路径并在defs按内容去重注册
// 入参: outline 轮廓回调, gid 字形编号
// 返回: string 定义ID（无轮廓时为空）
func (e *encoder) registerGlyphDef(outline gfxgo.GlyphOutlineFunc, gid uint32) string {
	p, ok := outline(gid)
	if !ok || p.Empty() {
		return ""
	}
	b := p.Bounds()
	span := max(b.Width(), b.Height())
	prec := max(e.prec, 3)
	if span > 0 && span < 10 {
		prec = max(prec, 5)
	} else if span > 0 && span < 100 {
		prec = max(prec, 4)
	}
	if span > 0 && span < 1e-2 {
		extra := int(math.Ceil(-math.Log10(span)))
		prec = min(max(prec, extra+4), 9)
	}
	d := e.encodePathBytesPrec(p, prec)
	if len(d) == 0 {
		return ""
	}
	return e.registerDef(`<path id="`, `" d="`+string(d)+`"/>`)
}

// finishFragment 刷出待合并路径并按统一栈逆序闭合全部未关闭图层与语义标签
func (e *encoder) finishFragment() {
	e.flushPendingFill()
	e.closeFramesTo(0)
}

// flushPendingFill 将已缓存的待合并纯色填充路径写入正文缓冲
func (e *encoder) flushPendingFill() {
	if !e.hasPending {
		return
	}
	e.body.WriteString(`<path d="`)
	e.body.Write(e.pendingData)
	e.body.WriteString(`" fill="`)
	e.body.WriteString(e.pendingFill)
	e.body.WriteString(`"/>`)
	e.hasPending = false
	e.pendingFill = ""
	e.pendingData = e.pendingData[:0]
	e.pendingCursor = pathCursor{}
	e.pendingOps = 0
}

// emitImageElement 向正文写出带变换、采样模式与透明度的SVG 2 image元素
// 入参: href 图像引用或Data URI, dst 局部目标矩形, totalMat 设备变换矩阵, filter 重采样模式, opacity 透明度
func (e *encoder) emitImageElement(href string, dst gfxgo.Rect, totalMat gfxgo.Matrix, filter gfxgo.FilterMode, opacity float32) {
	e.body.WriteString(`<image x="`)
	e.writeNum(&e.body, dst.Min.X)
	e.body.WriteString(`" y="`)
	e.writeNum(&e.body, dst.Min.Y)
	e.body.WriteString(`" width="`)
	e.writeNum(&e.body, dst.Width())
	e.body.WriteString(`" height="`)
	e.writeNum(&e.body, dst.Height())
	e.body.WriteString(`" preserveAspectRatio="none" href="`)
	e.body.WriteString(xmlEscaper.Replace(href))
	e.body.WriteByte('"')
	if filter == gfxgo.FilterNearest {
		e.body.WriteString(` image-rendering="pixelated"`)
	}
	if opacity < 1-1e-4 {
		e.body.WriteString(` opacity="`)
		e.writeNum(&e.body, float64(opacity))
		e.body.WriteByte('"')
	}
	e.writeTransformAttr(&e.body, totalMat)
	e.body.WriteString(`/>`)
}

// surfaceHref 按Surface.ID缓存并通过外置钩子或紧凑PNG Data URI返回图像引用地址
// 入参: s 图像表面
// 返回: string href字符串, error 编码或取消错误
func (e *encoder) surfaceHref(s *gfxgo.Surface) (string, error) {
	if s == nil || s.Width <= 0 || s.Height <= 0 {
		return "", nil
	}
	if s.ID != 0 {
		if href, ok := e.defs.imageHrefs[s.ID]; ok {
			return href, nil
		}
	}
	var href string
	var err error
	if e.opts.ImageHref != nil {
		href, err = e.opts.ImageHref(s)
	} else {
		href, err = e.encodeSurfacePNGDataURI(s)
	}
	if err != nil {
		return "", err
	}
	if s.ID != 0 && href != "" {
		e.defs.imageHrefs[s.ID] = href
	}
	return href, nil
}

// encodeSurfacePNGDataURI 复用PNGEncoder将Surface编码为紧凑base64 PNG Data URI并响应取消
// 入参: s 像素表面
// 返回: string Data URI字符串, error 编码或取消错误
func (e *encoder) encodeSurfacePNGDataURI(s *gfxgo.Surface) (string, error) {
	if err := e.ctx.Err(); err != nil {
		return "", err
	}
	pngEnc := e.ensurePNGEncoder()
	switch s.Format {
	case gfxgo.PixelGray1:
		return encodeGray1PNGDataURI(e.ctx, pngEnc, s)
	case gfxgo.PixelGray8:
		return encodeGray8PNGDataURI(e.ctx, pngEnc, s)
	default:
		img := s.ToImage()
		if img == nil {
			return "", nil
		}
		return encodeImagePNGDataURI(e.ctx, pngEnc, img, s.Opaque)
	}
}

// fallbackMaxPixels 遵循gfxgo.Limits零值不限制契约推导单次局部光栅回退的最大像素上限（仅做平台溢出防护）
// 返回: int64 最大像素面积上限
func (e *encoder) fallbackMaxPixels() int64 {
	maxPx := fallbackPlatformMaxPixels
	if e.opts.FallbackLimits.MaxPixels > 0 {
		maxPx = min(maxPx, e.opts.FallbackLimits.MaxPixels)
	}
	if e.opts.FallbackLimits.MaxMemoryBytes > 0 {
		memPx := max(e.opts.FallbackLimits.MaxMemoryBytes/8, 1)
		maxPx = min(maxPx, memPx)
	}
	return max(maxPx, 1)
}

// computeFallbackRasterDims 按回退DPI真实缩放比与可选安全预算计算局部光栅化像素尺寸与缩放倍率
// 入参: bounds 设备空间包围盒
// 返回: int 像素宽, int 像素高, float64 缩放倍率
func (e *encoder) computeFallbackRasterDims(bounds gfxgo.Rect) (int, int, float64) {
	w, h := bounds.Width(), bounds.Height()
	if w <= 0 || h <= 0 || math.IsNaN(w) || math.IsNaN(h) || math.IsInf(w, 0) || math.IsInf(h, 0) {
		return 0, 0, 0
	}
	scale := e.fallbackDPI / unitBaseDPI(e.opts.Unit)
	if !(scale > 0) || math.IsInf(scale, 0) {
		return 0, 0, 0
	}
	maxPx := e.fallbackMaxPixels()
	fw := w * scale
	fh := h * scale
	if fw > math.MaxInt32 {
		scale *= math.MaxInt32 / fw
		fw = w * scale
		fh = h * scale
	}
	if fh > math.MaxInt32 {
		scale *= math.MaxInt32 / fh
		fw = w * scale
		fh = h * scale
	}
	if fw*fh > float64(maxPx) {
		scale *= math.Sqrt(float64(maxPx) / (fw * fh))
	}
	pxW := max(1, int(math.Ceil(w*scale)))
	pxH := max(1, int(math.Ceil(h*scale)))
	if int64(pxW)*int64(pxH) > maxPx {
		shrink := math.Sqrt(float64(maxPx) / (float64(pxW) * float64(pxH)))
		scale *= shrink
		pxW = max(1, int(math.Floor(w*scale)))
		pxH = max(1, int(math.Floor(h*scale)))
		if int64(pxW)*int64(pxH) > maxPx {
			if pxW >= pxH {
				pxW = max(1, int(maxPx/int64(pxH)))
			} else {
				pxH = max(1, int(maxPx/int64(pxW)))
			}
		}
	}
	return pxW, pxH, scale
}

// clipBoundsToViewport 将设备空间包围盒裁剪至当前编码器有效视口（含负坐标子视口，无有效视口时保持原包围盒）
// 入参: bounds 原始设备包围盒
// 返回: gfxgo.Rect 裁剪后的有效包围盒
func (e *encoder) clipBoundsToViewport(bounds gfxgo.Rect) gfxgo.Rect {
	if bounds.Empty() {
		return gfxgo.Rect{}
	}
	if vp := e.viewportRect(); !vp.Empty() {
		return bounds.Intersect(vp)
	}
	return bounds
}

// estimateStrokeBounds 保守估算描边在设备空间中的包围盒用于局部光栅回退裁剪
// 入参: devPath 设备空间路径, style 描边样式, totalMat 设备变换矩阵
// 返回: gfxgo.Rect 设备空间保守包围盒
func (e *encoder) estimateStrokeBounds(devPath gfxgo.Path, style gfxgo.StrokeStyle, totalMat gfxgo.Matrix) gfxgo.Rect {
	if devPath.Empty() {
		return gfxgo.Rect{}
	}
	b := devPath.Bounds()
	scale := 1.0
	if !style.Hairline && !totalMat.IsIdentity() {
		scale = max(totalMat.MaxScale(), 1e-6)
	}
	w := max(style.Width, 1) * scale
	miter := 4.0
	if style.MiterLimit != nil && *style.MiterLimit > 0 {
		miter = *style.MiterLimit
	}
	pad := w*max(1.0, miter)*0.5 + 1
	return gfxgo.Rect{
		Min: gfxgo.Pt(b.Min.X-pad, b.Min.Y-pad),
		Max: gfxgo.Pt(b.Max.X+pad, b.Max.Y+pad),
	}
}

// rasterizeFillFallback 将无法原生表达的填充图元在设备局部包围盒内光栅化并嵌入SVG
// 入参: path 局部路径, rule 填充规则, totalMat 设备变换矩阵, paint 复杂着色器
// 返回: error 导出或取消错误
func (e *encoder) rasterizeFillFallback(path gfxgo.Path, rule gfxgo.FillRule, totalMat gfxgo.Matrix, paint gfxgo.Paint) error {
	devBounds := e.clipBoundsToViewport(path.Bounds().Transform(totalMat))
	if devBounds.Empty() {
		return nil
	}
	rec := gfxgo.NewRecorder()
	rec.SetMatrix(totalMat)
	rec.Fill(path, rule, paint)
	return e.rasterizeSceneFallback(rec.Finish(), devBounds, false, nil)
}

// rasterizeStrokeFallback 将无法原生表达的描边图元在设备局部包围盒内光栅化并嵌入SVG
// 入参: path 局部路径, style 描边样式, totalMat 设备变换矩阵, paint 复杂着色器, devBounds 设备空间包围盒
// 返回: error 导出或取消错误
func (e *encoder) rasterizeStrokeFallback(path gfxgo.Path, style gfxgo.StrokeStyle, totalMat gfxgo.Matrix, paint gfxgo.Paint, devBounds gfxgo.Rect) error {
	clipped := e.clipBoundsToViewport(devBounds)
	if clipped.Empty() {
		return nil
	}
	rec := gfxgo.NewRecorder()
	rec.SetMatrix(totalMat)
	rec.Stroke(path, style, paint)
	return e.rasterizeSceneFallback(rec.Finish(), clipped, false, nil)
}

// rasterizeSceneFallback 在指定设备区域内按安全预算光栅化局部或整场场景并输出为内联或外置image元素
// 入参: scene 源场景, bounds 设备坐标区域, applyRootMat 是否叠乘编码器根变换矩阵, bg 可选背景色
// 返回: error 导出或取消错误
func (e *encoder) rasterizeSceneFallback(scene *gfxgo.Scene, bounds gfxgo.Rect, applyRootMat bool, bg *gfxgo.Color) error {
	if err := e.ctx.Err(); err != nil {
		return err
	}
	bounds = e.clipBoundsToViewport(bounds)
	if bounds.Empty() || scene == nil || scene.Empty() {
		return nil
	}
	pxW, pxH, _ := e.computeFallbackRasterDims(bounds)
	if pxW <= 0 || pxH <= 0 {
		return nil
	}
	sx := float64(pxW) / bounds.Width()
	sy := float64(pxH) / bounds.Height()
	xf := gfxgo.Scale(sx, sy).Mul(gfxgo.Translate(-bounds.Min.X, -bounds.Min.Y))
	if applyRootMat {
		xf = xf.Mul(e.rootMat)
	}
	var surf *gfxgo.Surface
	var err error
	pooled := e.opts.ImageHref == nil
	if pooled {
		surf, err = gfxgo.AcquireSurface(pxW, pxH, gfxgo.PixelRGBA8Premul, gfxgo.SRGB())
	} else {
		surf, err = gfxgo.NewSurface(pxW, pxH, gfxgo.PixelRGBA8Premul, gfxgo.SRGB())
	}
	if err != nil {
		return err
	}
	if pooled {
		defer surf.Release()
	}
	if err := gfxgo.Render(e.ctx, scene, surf, gfxgo.RenderOptions{
		Transform:  xf,
		Background: bg,
		Limits:     e.opts.FallbackLimits,
	}); err != nil {
		return err
	}
	var href string
	if e.opts.ImageHref != nil {
		href, err = e.opts.ImageHref(surf)
	} else {
		href, err = encodeImagePNGDataURI(e.ctx, e.ensurePNGEncoder(), surf.ToImage(), surf.Opaque)
	}
	if err != nil || href == "" {
		return err
	}
	e.flushPendingFill()
	e.emitImageElement(href, bounds, gfxgo.Identity(), gfxgo.FilterBilinear, 1)
	return nil
}

// formatNumPrecBytes 使用复用栈缓冲按指定精度格式化紧凑浮点数切片，零字符串分配
// 入参: v 浮点数, prec 小数精度位数
// 返回: []byte 紧凑数字字节切片
func (e *encoder) formatNumPrecBytes(v float64, prec int) []byte {
	if math.Abs(v) < 1e-12 || v-v != 0 || math.IsInf(v, 0) {
		e.numBuf[0] = '0'
		return e.numBuf[:1]
	}
	buf := strconv.AppendFloat(e.numBuf[:0], v, 'f', prec, 64)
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
		e.numBuf[0] = '0'
		return e.numBuf[:1]
	}
	return buf
}

// formatNumBytes 使用复用栈缓冲按配置精度格式化紧凑浮点数切片，零字符串分配
// 入参: v 浮点数
// 返回: []byte 紧凑数字字节切片
func (e *encoder) formatNumBytes(v float64) []byte {
	return e.formatNumPrecBytes(v, e.prec)
}

// writeNum 零分配将紧凑浮点数写入目标缓冲
// 入参: buf 目标缓冲, v 浮点数
func (e *encoder) writeNum(buf *bytes.Buffer, v float64) {
	buf.Write(e.formatNumBytes(v))
}

// writeNumPrec 按指定小数精度零分配将紧凑浮点数写入目标缓冲
// 入参: buf 目标缓冲, v 浮点数, prec 小数精度位数
func (e *encoder) writeNumPrec(buf *bytes.Buffer, v float64, prec int) {
	buf.Write(e.formatNumPrecBytes(v, prec))
}

// writeMatrixCoeff 以高有效数字精度写出矩阵线性分量，避免小比例或低Precision下舍入失真或归零
// 入参: buf 目标缓冲, v 矩阵线性分量
func (e *encoder) writeMatrixCoeff(buf *bytes.Buffer, v float64) {
	if math.Abs(v) < 1e-12 || v-v != 0 || math.IsInf(v, 0) {
		buf.WriteByte('0')
		return
	}
	sigPrec := max(e.prec+3, 6)
	if math.Abs(v) < 1e-3 {
		buf.Write(strconv.AppendFloat(e.numBuf[:0], v, 'g', sigPrec, 64))
		return
	}
	buf.Write(e.formatNumPrecBytes(v, sigPrec))
}

// fmtNum 按配置小数精度格式化浮点数并去除尾部多余零
// 入参: v 浮点数
// 返回: string 紧凑数字字符串
func (e *encoder) fmtNum(v float64) string {
	return string(e.formatNumBytes(v))
}
