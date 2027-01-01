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
	"context"
	"encoding/binary"
	"image"
	"image/color"
	"io"
	"math"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
)

// tileSize、softMaskLRUCap、glyphL1Slots与compiledOp紧凑标志位定义
const (
	tileSize            = 128
	softMaskLRUCap      = 8
	glyphL1Slots        = 512
	opFlagIsRect        = uint8(1 << 0)
	opFlagHasInv        = uint8(1 << 1)
	opFlagHasPaintInv   = uint8(1 << 2)
	opFlagNeedsBackdrop = uint8(1 << 3)
	opFlagGradHasBg     = uint8(1 << 4)
	opFlagGradOpaque    = uint8(1 << 5)
)

// whiteRowTemplate、tileRGBAPool、tileAlphaPool、tileFloatPool、tileWorkspacePool、renderFramePool与defaultEngine分别保存全白瓦片行模板、缓冲池与默认CPU引擎
var (
	whiteRowTemplate [512]byte
	tileRGBAPool     = sync.Pool{
		New: func() any {
			return new(tileRGBABuf)
		},
	}
	tileAlphaPool = sync.Pool{
		New: func() any {
			return new(tileAlphaBuf)
		},
	}
	tileFloatPool = sync.Pool{
		New: func() any {
			return new(tileFloatBuf)
		},
	}
	tileWorkspacePool = sync.Pool{
		New: func() any {
			return &tileWorkspace{
				layerStack: make([]tileLayerState, 0, 16),
				rgbaFree:   make([]*tileRGBABuf, 0, 2),
				alphaFree:  make([]*tileAlphaBuf, 0, 2),
				floatFree:  make([]*tileFloatBuf, 0, 2),
			}
		},
	}
	renderFramePool = sync.Pool{
		New: func() any {
			return new(preparedRenderFrame)
		},
	}
	defaultEngine Engine = CPUEngine{}
)

// RenderOptions 配置场景渲染变换、视口区域、背景色、色彩空间、并发度、曲线容差、HDR峰值亮度、字形缓存、条带高度与资源上限
type RenderOptions struct {
	Transform   Matrix
	Region      *image.Rectangle
	Background  *Color
	ColorSpace  ColorSpace
	Workers     int
	Tolerance   float64
	HDRPeakNits float64
	GlyphCache  *GlyphCache
	BandHeight  int
	Limits      Limits
}

// Engine 定义可插拔图形执行后端接口（内置CPU分块引擎，支持扩展GPU后端）
type Engine interface {
	Name() string
	Render(ctx context.Context, scene *Scene, dst *Surface, opts RenderOptions) error
}

// CPUEngine 提供零依赖、多核Tile分块并发、解析面积抗锯齿的高性能CPU光栅执行后端
type CPUEngine struct{}

// compiledOp 保存展平子场景与变换后的64字节紧凑热头命令，冷字段按索引存放在帧级SoA仓库中
type compiledOp struct {
	pxBounds   image.Rectangle
	solidColor Color
	pairIdx    int32
	dataIdx    int32
	paintIdx   int32
	op         sceneOp
	rule       FillRule
	blend      BlendMode
	flags      uint8
}

// compiledPathData 保存opFill命令的几何路径、变换矩阵、包围盒与帧级预展平边表
type compiledPathData struct {
	path      Path
	matrix    Matrix
	bounds    Rect
	solidRect Rect
	flatPath  *compiledFlatPath
}

// compiledPaintData 保存非纯色着色器的完整规格、逆矩阵、渐变LUT、网格BVH与底纹表面
type compiledPaintData struct {
	paint       Paint
	paintInv    Matrix
	mesh        *meshBVH
	gradLUT     *[1024]uint32
	gradBgPx    uint32
	patternSurf *Surface
	patternTile Rect
}

// compiledImageData 保存opDrawImage与opDrawMask命令的源表面、变换矩阵、包围盒与轴对齐预编译计划
type compiledImageData struct {
	surface   *Surface
	dstRect   Rect
	bounds    Rect
	matrix    Matrix
	invMatrix Matrix
	imgPlan   *compiledImagePlan
	filter    FilterMode
	opacity   float32
}

// compiledLayerData 保存opPushLayer命令的图层规格、变换矩阵、包围盒、软蒙版LUT、帧级预计算裁剪框与预展平裁剪边表
type compiledLayerData struct {
	layer           LayerSpec
	matrix          Matrix
	bounds          Rect
	contentPxBounds image.Rectangle
	maskLUT         *[256]uint8
	clipFlat        *compiledFlatPath
	layerBounds     image.Rectangle
	clipBounds      image.Rectangle
	clipAxisRect    image.Rectangle
	clipFloatRect   Rect
	clipInnerRect   image.Rectangle
	hasClipAxis     bool
	hasClipFloat    bool
}

// glyphTileIndex 保存有序或局部聚集字形序列的按瓦片步长切片范围索引，实现单瓦片O(1)子切片裁剪
type glyphTileIndex struct {
	minBucket int32
	off       int32
	count     int32
	vertical  bool
}

// compiledGlyphData 保存opDrawGlyphRun命令在扁平Arena中的字形切片区间、包围盒与可选瓦片索引下标
type compiledGlyphData struct {
	bounds     Rect
	glyphStart int32
	glyphEnd   int32
	tileIdx    int32
}

// compiledOpArena 以SoA形式存放整帧命令冷数据与扁平字形Arena，配合64字节热头提升Tile Binning与遍历缓存命中率
type compiledOpArena struct {
	paths          []compiledPathData
	paints         []compiledPaintData
	images         []compiledImageData
	layers         []compiledLayerData
	glyphs         []compiledGlyphData
	glyphPool      []compiledGlyph
	glyphTileIdx   []glyphTileIndex
	glyphTileStart []int32
	glyphTileEnd   []int32
	patSurfaces    []*Surface
	gradLUTPool    []*[1024]uint32
	gradLUTUsed    int
	opacityChunks  []*[32]float32
	opacityUsed    int
}

// glyphL1Entry 保存Worker本地512槽无锁直映字形缓存条目
type glyphL1Entry struct {
	key   glyphCacheKey
	bm    *glyphBitmap
	valid bool
}

// bandBatch 描述持久化Band Worker池单条带并发执行的瓦片批次任务与完成同步状态
type bandBatch struct {
	curBand     *Surface
	bandRect    image.Rectangle
	tileStart   int
	bandTiles   int
	bandCleared bool
	nextTask    atomic.Int64
	errOnce     sync.Once
	firstErr    error
	panicVal    any
	wg          sync.WaitGroup
}

// patternCacheKey 标识单帧渲染期间可复用的预编译底纹单元规格
type patternCacheKey struct {
	sceneID uint64
	bounds  Rect
	xStep   float64
	yStep   float64
	w       int
	h       int
}

// compiledPattern 保存帧内缓存的预渲染底纹表面及逻辑底纹单元区域
type compiledPattern struct {
	surf *Surface
	tile Rect
}

// tileOpSpan 表示单个瓦片桶命中的连续compiledOp索引区间[start,end)
type tileOpSpan struct {
	start int
	end   int
}

// strokeCompileJob 保存待并发轮廓展开的描边任务参数与目标命令槽位
type strokeCompileJob struct {
	opIdx    int
	path     Path
	style    StrokeStyle
	matrix   Matrix
	tol      float64
	hairline bool
}

// tileRGBABuf 封装定长瓦片RGBA8缓冲与内嵌Surface头，供sync.Pool零装箱零分配复用
type tileRGBABuf struct {
	surf Surface
	data [tileSize * tileSize * 4]byte
}

// tileAlphaBuf 封装定长瓦片Alpha8掩码缓冲，供sync.Pool零装箱复用
type tileAlphaBuf struct {
	data [tileSize * tileSize]byte
}

// tileFloatBuf 封装定长瓦片float32形状/透明数组及内嵌合成状态头，消除Knockout与非隔离图层瓦片级堆分配
type tileFloatBuf struct {
	knockout knockoutState
	nonIso   nonIsolatedGroup
	tracker  shapeTracker
	data     [tileSize * tileSize]float32
}

// softMaskCacheEntry 保存单瓦片8槽LRU软蒙版缓存的键、渲染表面、复用缓冲与最近使用时间戳
type softMaskCacheEntry struct {
	mask     *SoftMask
	mat      Matrix
	rect     image.Rectangle
	surf     *Surface
	ownBuf   *tileRGBABuf
	memBytes int64
	stamp    uint32
	valid    bool
}

// tileWorkspace 为单个渲染Worker持久复用解析光栅器、图层栈、离屏/掩码/float32缓冲、512槽无锁L1字形缓存与带脏位图的8槽软蒙版LRU
type tileWorkspace struct {
	ras         *analyticRasterizer
	layerStack  []tileLayerState
	rgbaFree    []*tileRGBABuf
	alphaFree   []*tileAlphaBuf
	floatFree   []*tileFloatBuf
	glyphL1     [glyphL1Slots]glyphL1Entry
	glyphL1Used bool
	maskCache   [softMaskLRUCap]softMaskCacheEntry
	maskStamp   uint32
	maskUsed    uint8
}

// tileLayerState 保存瓦片渲染执行时的单层裁剪与离屏合成状态
type tileLayerState struct {
	spec             LayerSpec
	maskLUT          *[256]uint8
	matrix           Matrix
	clipRect         image.Rectangle
	outClip          image.Rectangle
	offRect          image.Rectangle
	prevTileRect     image.Rectangle
	prevFrameClip    image.Rectangle
	prevTileRow      int
	prevMask         []byte
	layerMask        []byte
	lazyMask         []byte
	ownMaskBuf       *tileAlphaBuf
	offscreen        *Surface
	ownOffBuf        *tileRGBABuf
	ownBackBuf       *tileRGBABuf
	ownBackSurf      *Surface
	ownFilterSurf    *Surface
	ownKnockoutBuf   *tileFloatBuf
	ownAlphaBuf      *tileFloatBuf
	ownTrackerBuf    *tileFloatBuf
	memBytes         int64
	prevTarget       *Surface
	prevOrigin       image.Point
	knockout         *knockoutState
	prevKnockout     *knockoutState
	nonIsolated      *nonIsolatedGroup
	prevNonIsolated  *nonIsolatedGroup
	tracker          *shapeTracker
	prevTracker      *shapeTracker
	prevFloatClip    Rect
	prevFloatInner   image.Rectangle
	prevFloatOwner   int
	prevHasFloatClip bool
	skipped          bool
}

// flatCompileJob 保存待并发帧级展平的跨瓦片填充路径或图层裁剪路径任务
type flatCompileJob struct {
	idx     int32
	isLayer bool
}

// binTopItem 保存Tile Binning阶段的顶层图元或顶层图层命令区间与瓦片包围盒
type binTopItem struct {
	start, end         int
	tx0, ty0, tx1, ty1 int
}

// coldGlyphJob 保存待多核并发光栅化的冷字形轮廓、子像素矩阵与目标结果位图指针
type coldGlyphJob struct {
	key    glyphCacheKey
	path   Path
	subMat Matrix
	pb     image.Rectangle
	rule   FillRule
	tol    float64
	bm     *glyphBitmap
}

// coldGlyphRef 记录扁平字形Arena中待回填的占位槽位与对应冷字形任务索引
type coldGlyphRef struct {
	poolIdx int32
	jobIdx  int32
}

// pendingGlyphBatch 记录包含冷字形的opDrawGlyphRun命令与冷仓库槽位，供回填后确定顺序紧缩与重建瓦片索引
type pendingGlyphBatch struct {
	opIdx int
	gIdx  int32
}

// compiledGradLUT 保存帧内可复用的已编译1024级渐变查找表及其哈希链索引
type compiledGradLUT struct {
	spec   *GradientSpec
	hash   uint64
	lut    *[1024]uint32
	bgPx   uint32
	hasBg  bool
	opaque bool
	next   int
}

// sceneCompileState 保存帧级场景编译期的上下文、底纹与渐变LUT去重缓存以及描边与冷字形并发队列
type sceneCompileState struct {
	b           *budget
	tol         float64
	format      PixelFormat
	space       ColorSpace
	hdrPeakNits float64
	fastGrad    bool
	parallel    bool
	glyphCache  *GlyphCache
	ws          *tileWorkspace
	patCache    map[patternCacheKey]compiledPattern
	gradEntries []compiledGradLUT
	gradByPtr   map[*GradientSpec]int
	gradByHash  map[uint64]int
	out         []compiledOp
	arena       *compiledOpArena
	strokeJobs  []strokeCompileJob
	coldJobs    []coldGlyphJob
	coldRefs    []coldGlyphRef
	coldBatches []pendingGlyphBatch
	coldByKey   map[glyphCacheKey]int
}

// preparedRenderFrame 保存帧级编译后的紧凑命令热头、SoA冷数据仓库、静态灰阶判定、滤镜标记、池化瓦片分桶与背景编码
type preparedRenderFrame struct {
	ops             []compiledOp
	arena           compiledOpArena
	hasGlobalFilter bool
	isGray          bool
	cols            int
	rows            int
	bins            [][]tileOpSpan
	flatBins        []tileOpSpan
	coverStart      []int
	binCounts       []int
	binItems        []binTopItem
	strokeJobs      []strokeCompileJob
	flatJobs        []flatCompileJob
	gradEntries     []compiledGradLUT
	gradByPtr       map[*GradientSpec]int
	gradByHash      map[uint64]int
	coldJobs        []coldGlyphJob
	coldRefs        []coldGlyphRef
	coldBatches     []pendingGlyphBatch
	coldByKey       map[glyphCacheKey]int
	tileIndices     []int
	hasBg           bool
	bgEncoded       Color
}

// paintSpanEval 保存Span级预计算的着色器仿射步进、缩放尺度、底纹周期步长与预乘纯色状态，避免逐像素重复求值与反预乘
type paintSpanEval struct {
	kind        PaintKind
	paint       Paint
	mesh        *meshBVH
	paintInv    Matrix
	affine      bool
	valid       bool
	m0, m1, m2  float64
	m3, m4, m5  float64
	scaleX      float64
	scaleY      float64
	patSurf     *Surface
	patTile     Rect
	xStep       float64
	yStep       float64
	patStepX    float64
	patStepY    float64
	patUScale   float64
	patVScale   float64
	patSpread   SpreadMode
	solidPremul Color
	imgMaskCol  Color
	imgOpacity  float32
	toneMap     bool
	hdrPeakNits float64
}

// paintRowState 保存单条水平扫描行的仿射局部坐标与底纹增量回绕游标
type paintRowState struct {
	lx, ly     float64
	dx, dy     float64
	tx, ty     float64
	stepX      float64
	stepY      float64
	xStep      float64
	yStep      float64
	isPattern  bool
	stepAffine bool
}

// init 填充白色瓦片行模板
func init() {
	for i := range whiteRowTemplate {
		whiteRowTemplate[i] = 0xFF
	}
}

// Render 使用内置CPU分块并发引擎将不可变Scene渲染至目标Surface
// 入参: ctx 取消Context, scene 不可变场景, dst 目标像素表面, opts 渲染选项
// 返回: error 渲染或取消错误
func Render(ctx context.Context, scene *Scene, dst *Surface, opts RenderOptions) error {
	return defaultEngine.Render(ctx, scene, dst, opts)
}

// RenderImage 分配指定尺寸RGBA8图像并完成场景渲染
// 入参: ctx 取消Context, scene 不可变场景, width 宽度, height 高度, opts 渲染选项
// 返回: *image.RGBA 渲染图像, error 渲染错误
func RenderImage(ctx context.Context, scene *Scene, width, height int, opts RenderOptions) (*image.RGBA, error) {
	if width <= 0 || height <= 0 {
		return nil, ErrInvalid
	}
	b := newBudget(ctx, opts.Limits)
	if err := b.checkContext(); err != nil {
		return nil, err
	}
	if exceedsPixelLimit(width, height, b.limits.MaxPixels) {
		return nil, ErrLimit
	}
	totalBytes, ok := checkedSurfaceMemBytes(width, height, PixelRGBA8Premul)
	if !ok {
		return nil, ErrLimit
	}
	if b.limits.MaxMemoryBytes > 0 && totalBytes > b.limits.MaxMemoryBytes {
		return nil, ErrLimit
	}
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	if err := RenderInto(ctx, scene, img, opts); err != nil {
		return nil, err
	}
	return img, nil
}

// RenderInto 零拷贝将不可变Scene直接渲染到调用方提供的*image.RGBA缓冲
// 入参: ctx 取消Context, scene 不可变场景, dst 目标RGBA图像, opts 渲染选项
// 返回: error 渲染错误
func RenderInto(ctx context.Context, scene *Scene, dst *image.RGBA, opts RenderOptions) error {
	surf, err := SurfaceFromRGBA(dst, opts.ColorSpace)
	if err != nil {
		return err
	}
	return Render(ctx, scene, surf, opts)
}

// RenderBands 复用128x128瓦片分桶与帧级持久化Worker池按水平条带流式渲染不可变Scene，避免整页画布峰值内存分配
// 入参: ctx 取消Context, scene 不可变场景, width 输出宽度, height 输出高度, opts 渲染选项, onBand 条带回调（回调返回后band缓冲将被复用）
// 返回: error 渲染、回调或取消错误
func RenderBands(ctx context.Context, scene *Scene, width, height int, opts RenderOptions, onBand func(bandRect image.Rectangle, band *Surface) error) error {
	if onBand == nil {
		return ErrInvalid
	}
	b, region, err := prepareRenderTarget(ctx, width, height, opts, true)
	if err != nil || region.Empty() {
		return err
	}
	space := opts.ColorSpace
	if sameColorSpace(space, ColorSpace{}) {
		space = SRGB()
	}
	bandH := opts.BandHeight
	if bandH <= 0 {
		bandH = defaultBandHeight(region.Dx(), region.Dy(), 1)
	} else {
		bandH = alignBandHeight(bandH, region.Dy())
	}
	frame, err := prepareRenderFrame(b, scene, region, PixelRGBA8Premul, space, opts, true)
	if err != nil {
		return err
	}
	defer frame.release()
	return renderBandsPrepared(b, frame, region, space, bandH, nil, opts, nil, onBand)
}

// RenderPNGContext 通过大带零拷贝流式渲染、增量无损色深/调色板探测与复用前带已滤波窗口输出标准无损PNG
// 入参: ctx 取消Context, w 目标输出流, scene 不可变场景, width 输出宽度, height 输出高度, renderOpts 渲染选项, pngOpts PNG编码选项
// 返回: error 渲染、编码、写入或取消错误
func RenderPNGContext(ctx context.Context, w io.Writer, scene *Scene, width, height int, renderOpts RenderOptions, pngOpts PNGEncodeOptions) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if w == nil {
		return ErrInvalid
	}
	b, region, err := prepareRenderTarget(ctx, width, height, renderOpts, false)
	if err != nil {
		return err
	}
	outW, outH := region.Dx(), region.Dy()
	if int64(outW) > math.MaxInt32 || int64(outH) > math.MaxInt32 {
		return ErrInvalid
	}
	space := renderOpts.ColorSpace
	if sameColorSpace(space, ColorSpace{}) {
		space = SRGB()
	}
	frame, err := prepareRenderFrame(b, scene, region, PixelRGBA8Premul, space, renderOpts, true)
	if err != nil {
		return err
	}
	defer frame.release()
	opaque := pngOpts.KnownOpaque || frameIsOpaque(frame, region, PixelRGBA8Premul, space, renderOpts.HDRPeakNits)
	isGray := frame.isGray
	pngWorkers := pngOpts.Workers
	if pngWorkers <= 0 {
		if renderOpts.Workers == 1 {
			pngWorkers = 1
		} else if renderOpts.Workers > 1 {
			pngWorkers = min(renderOpts.Workers, 8)
		} else {
			pngWorkers = min(8, runtime.GOMAXPROCS(0))
		}
	}
	srcRowBytes64 := int64(outW) * 4
	srcRowBytes := int(srcRowBytes64)
	bandH := renderOpts.BandHeight
	if bandH > 0 {
		bandH = alignBandHeight(bandH, outH)
	} else {
		bandH = defaultBandHeight(outW, outH, pngWorkers)
	}
	numBands := (outH-1)/bandH + 1
	if pngWorkers > numBands {
		pngWorkers = numBands
	}
	level := normalizePNGLevel(pngOpts.CompressionLevel)
	var probeLimit int64
	if pngOpts.MaxProbeBytes > 0 {
		probeLimit = pngOpts.MaxProbeBytes
	}
	if b.limits.MaxMemoryBytes > 0 {
		memCap := b.limits.MaxMemoryBytes / 2
		if probeLimit == 0 || memCap < probeLimit {
			probeLimit = memCap
		}
	}
	probing := level != 0 && pngOpts.MaxProbeBytes >= 0 && !frameLikelyHighColor(frame, region) && !(isGray && opaque && frameLikelyHighGray(frame, region))
	var scanner pngStreamScanner
	if probing {
		scanner.init(true, opaque)
	}
	var probedBandsBuf [32]pngProbeBand
	probedBands := probedBandsBuf[:0]
	var probeArena pngProbeArena
	var probeRowsBuf *pngProbeRowsBuf
	var probeRowSlab [][]byte
	var sameSlabBuf *pngSameSlabBuf
	var sameSlab []bool
	var sameOff int
	var prevProbeTailBuf *pngPrevRowBuf
	var prevProbeTail []byte
	if probing {
		sameSlabBuf = acquirePNGSameSlab(outH)
		sameSlab = sameSlabBuf.data
		defer releasePNGSameSlab(sameSlabBuf)
		probeRowsBuf = acquirePNGProbeRows(min(outH, 1024))
		probeRowSlab = probeRowsBuf.rows
	}
	defer func() {
		if probeRowsBuf != nil {
			probeRowsBuf.rows = probeRowSlab
			releasePNGProbeRows(probeRowsBuf)
		}
		probeArena.release()
		releasePNGPrevRow(prevProbeTailBuf)
	}()
	var streamEnc *PNGStreamEncoder
	var iw *pngIDATWriter
	var streamScan pngScanResult
	type pngBandResult struct {
		state  *pngStripeState
		adler  uint32
		rawLen int64
		err    error
	}
	var ordered chan (<-chan pngBandResult)
	var inflightSem chan struct{}
	var pipeCtx context.Context
	var cancel context.CancelFunc
	var combinedAdler uint32
	var writeErr error
	var encWG sync.WaitGroup
	var consumerDone chan struct{}
	var prevWarmBuf *pngPrevRowBuf
	var prevWarmRows int
	var prevWarmHasPrev bool
	var prevWarmPremul bool
	var prevTailSlot *pngTailSlot
	streamActive := false
	pipelineClosed := false
	closePipeline := func() {
		if !streamActive || pipelineClosed {
			return
		}
		pipelineClosed = true
		if ordered == nil {
			return
		}
		close(ordered)
		<-consumerDone
		encWG.Wait()
		prevTailSlot.release()
		prevTailSlot = nil
		if prevWarmBuf != nil {
			releasePNGPrevRow(prevWarmBuf)
			prevWarmBuf = nil
			prevWarmRows = 0
			prevWarmHasPrev = false
		}
	}
	defer func() {
		closePipeline()
		if cancel != nil {
			cancel()
		}
		if iw != nil {
			releasePNGIDATWriter(iw)
		}
		if streamEnc != nil {
			_ = streamEnc.Close()
		}
	}()
	startStreaming := func() error {
		streamActive = true
		if pngWorkers <= 1 {
			var eerr error
			streamEnc, eerr = NewPNGStreamEncoder(w, PNGStreamOptions{
				Width:            outW,
				Height:           outH,
				Opaque:           opaque,
				Gray:             isGray,
				CompressionLevel: pngOpts.CompressionLevel,
				TextChunks:       pngOpts.TextChunks,
				Encoder:          pngOpts.Encoder,
			})
			return eerr
		}
		switch {
		case isGray && opaque:
			streamScan = pngScanResult{colorType: 0, bitDepth: 8, bpp: 1}
		case isGray:
			streamScan = pngScanResult{colorType: 4, bitDepth: 8, bpp: 2}
		case opaque:
			streamScan = pngScanResult{colorType: 2, bitDepth: 8, bpp: 3}
		default:
			streamScan = pngScanResult{colorType: 6, bitDepth: 8, bpp: 4}
		}
		if err := writePNGSignatureAndIHDR(w, outW, outH, 8, streamScan.colorType, pngOpts.TextChunks); err != nil {
			return err
		}
		iw = acquirePNGIDATWriter(w)
		zlibHdr := pngZlibHeader(level)
		if _, err := iw.Write(zlibHdr[:]); err != nil {
			return err
		}
		maxInflight := min(pngWorkers, 4)
		inflightSem = make(chan struct{}, maxInflight)
		ordered = make(chan (<-chan pngBandResult), maxInflight)
		pipeCtx, cancel = context.WithCancel(ctx)
		consumerDone = make(chan struct{})
		go func() {
			defer close(consumerDone)
			first := true
			stitch := pngBitStitcher{dst: iw}
			for ch := range ordered {
				res := <-ch
				if writeErr == nil {
					if res.err != nil {
						writeErr = res.err
						cancel()
					} else if err := stitch.append(res.state.buf.Bytes(), res.state.tailByte, res.state.tailBits, res.state.usedStored); err != nil {
						writeErr = err
						cancel()
					} else if first {
						combinedAdler = res.adler
						first = false
					} else {
						combinedAdler = pngAdler32Combine(combinedAdler, res.adler, res.rawLen)
					}
				}
				pngOpts.Encoder.release(res.state)
				<-inflightSem
			}
			if writeErr == nil {
				if err := stitch.finish(); err != nil {
					writeErr = err
				}
			}
		}()
		return nil
	}
	submitStreamBand := func(band *Surface, bandOwned, isLast bool) error {
		if streamEnc != nil {
			err := streamEnc.WriteSurfaceBand(ctx, band)
			if bandOwned {
				band.Release()
			}
			return err
		}
		submitSurf := band
		if !bandOwned {
			cloned, cerr := acquireSurfaceRaw(band.Width, band.Height, PixelRGBA8Premul, space)
			if cerr != nil {
				return cerr
			}
			cloned.Opaque = band.Opaque
			copy(cloned.Data, band.Data)
			submitSurf = cloned
		}
		select {
		case inflightSem <- struct{}{}:
		case <-pipeCtx.Done():
			submitSurf.Release()
			return pipeCtx.Err()
		}
		ch := make(chan pngBandResult, 1)
		select {
		case ordered <- ch:
		case <-pipeCtx.Done():
			<-inflightSem
			submitSurf.Release()
			return pipeCtx.Err()
		}
		warmCopy := prevWarmBuf
		curWarmRows := prevWarmRows
		curWarmHasPrev := prevWarmHasPrev
		curWarmPremul := prevWarmPremul
		prevWarmBuf = nil
		prevWarmRows = 0
		prevWarmHasPrev = false
		prevWarmPremul = true
		if !isLast {
			streamRowLen := int64(outW) * int64(streamScan.bpp)
			warmTargetRows := int(min(max(int64(1), (int64(pngFlateWindowSize)+streamRowLen)/(streamRowLen+1)), int64(256)))
			nextRows := min(submitSurf.Height, warmTargetRows)
			startRow := submitSurf.Height - nextRows
			var nextWarmPrev []byte
			if startRow > 0 {
				nextWarmPrev = submitSurf.Data[(startRow-1)*submitSurf.Stride : (startRow-1)*submitSurf.Stride+srcRowBytes]
			} else if warmCopy != nil && curWarmRows > 0 {
				offLast := curWarmRows - 1
				if curWarmHasPrev {
					offLast++
				}
				nextWarmPrev = warmCopy.data[offLast*srcRowBytes : (offLast+1)*srcRowBytes]
			}
			nextHasPrev := len(nextWarmPrev) == srcRowBytes
			extra := 0
			if nextHasPrev {
				extra = 1
			}
			maxWarmRows := int64(surfaceMaxAllocBytes) / srcRowBytes64
			if int64(extra+nextRows) > maxWarmRows {
				nextHasPrev = false
				extra = 0
				nextRows = 0
			}
			if nextRows > 0 {
				nextBuf := acquirePNGPrevRow((extra + nextRows) * srcRowBytes)
				if nextHasPrev {
					copy(nextBuf.data[:srcRowBytes], nextWarmPrev)
				}
				for r := range nextRows {
					sy := startRow + r
					copy(nextBuf.data[(extra+r)*srcRowBytes:(extra+r+1)*srcRowBytes], submitSurf.Data[sy*submitSurf.Stride:sy*submitSurf.Stride+srcRowBytes])
				}
				prevWarmBuf = nextBuf
				prevWarmRows = nextRows
				prevWarmHasPrev = nextHasPrev
				prevWarmPremul = true
			}
		}
		ptSlot := prevTailSlot
		var otSlot *pngTailSlot
		if !isLast {
			otSlot = &pngTailSlot{}
			prevTailSlot = otSlot
		} else {
			prevTailSlot = nil
		}
		encWG.Add(1)
		go func(surf *Surface, warmBuf *pngPrevRowBuf, wRows int, wHasPrev, wPremul bool, pt, ot *pngTailSlot, last bool, out chan<- pngBandResult) {
			defer func() {
				releasePNGPrevRow(warmBuf)
				surf.Release()
				encWG.Done()
			}()
			var prevBytes, warmPix, warmPrev []byte
			if warmBuf != nil && wRows > 0 {
				if wHasPrev {
					warmPrev = warmBuf.data[:srcRowBytes]
					warmPix = warmBuf.data[srcRowBytes : (1+wRows)*srcRowBytes]
				} else {
					warmPix = warmBuf.data[:wRows*srcRowBytes]
				}
				prevBytes = warmPix[(wRows-1)*srcRowBytes : wRows*srcRowBytes]
			}
			st, adler, rawLen, berr := encodePNGRGBABand(pipeCtx, pngOpts.Encoder, surf.Data, prevBytes, pt, ot, warmPix, warmPrev, wRows, wPremul, nil, outW, surf.Height, surf.Stride, &streamScan, level, true, last)
			out <- pngBandResult{state: st, adler: adler, rawLen: rawLen, err: berr}
		}(submitSurf, warmCopy, curWarmRows, curWarmHasPrev, curWarmPremul, ptSlot, otSlot, isLast, ch)
		return nil
	}
	submitProbedBands := func(colors *[256]pngPalEntry) error {
		if streamEnc != nil {
			for i := range probedBands {
				if err := streamEnc.writeProbedBand(ctx, &probedBands[i], colors, outW); err != nil {
					probedBands = probedBands[:0]
					probeArena.release()
					return err
				}
			}
			probedBands = probedBands[:0]
			probeArena.release()
			return nil
		}
		rowLen := outW * streamScan.bpp
		streamRowLen := int64(rowLen)
		warmTargetRows := int(min(max(int64(1), (int64(pngFlateWindowSize)+streamRowLen)/(streamRowLen+1)), int64(256)))
		maxPackWarmRows := int64(surfaceMaxAllocBytes) / max(streamRowLen, int64(1))
		maxRGBAWarmRows := int64(surfaceMaxAllocBytes) / srcRowBytes64
		var curPackBuf *pngPrevRowBuf
		var curWarmRows int
		var curWarmHasPrev bool
		var prevBandLastIdx []byte
		nProbed := len(probedBands)
		for i := range nProbed {
			pb := probedBands[i]
			probedBands[i] = pngProbeBand{}
			select {
			case inflightSem <- struct{}{}:
			case <-pipeCtx.Done():
				releasePNGPrevRow(curPackBuf)
				probedBands = probedBands[:0]
				return pipeCtx.Err()
			}
			ch := make(chan pngBandResult, 1)
			select {
			case ordered <- ch:
			case <-pipeCtx.Done():
				<-inflightSem
				releasePNGPrevRow(curPackBuf)
				probedBands = probedBands[:0]
				return pipeCtx.Err()
			}
			bandPackBuf := curPackBuf
			bandWarmRows := curWarmRows
			bandWarmHasPrev := curWarmHasPrev
			curPackBuf = nil
			curWarmRows = 0
			curWarmHasPrev = false
			maxRows := maxPackWarmRows
			if i == nProbed-1 {
				maxRows = maxRGBAWarmRows
			}
			nextRows := min(pb.height, warmTargetRows)
			if int64(nextRows) > maxRows {
				nextRows = int(maxRows)
			}
			startRow := pb.height - nextRows
			curIdx := prevBandLastIdx
			var startPrevIdx []byte
			rIdx := 0
			if startRow == 0 {
				startPrevIdx = prevBandLastIdx
			} else {
				for ry := range startRow {
					if !pb.same[ry] {
						curIdx = pb.rows[rIdx]
						rIdx++
					}
					if ry == startRow-1 {
						startPrevIdx = curIdx
					}
				}
			}
			nextHasPrev := len(startPrevIdx) == outW && int64(1+nextRows) <= maxRows
			extra := 0
			if nextHasPrev {
				extra = 1
			}
			if i < nProbed-1 {
				if nextRows > 0 {
					nextBuf := acquirePNGPrevRow((extra + nextRows) * rowLen)
					if nextHasPrev {
						unpackProbeRowToTarget(nextBuf.data[:rowLen], startPrevIdx, colors, streamScan.colorType)
					}
					for ry := startRow; ry < pb.height; ry++ {
						if !pb.same[ry] {
							curIdx = pb.rows[rIdx]
							rIdx++
						}
						r := ry - startRow
						dst := nextBuf.data[(extra+r)*rowLen : (extra+r+1)*rowLen]
						if r == 0 && pb.same[ry] && nextHasPrev {
							copy(dst, nextBuf.data[:rowLen])
						} else if r > 0 && pb.same[ry] {
							copy(dst, nextBuf.data[(extra+r-1)*rowLen:(extra+r)*rowLen])
						} else if len(curIdx) == outW {
							unpackProbeRowToTarget(dst, curIdx, colors, streamScan.colorType)
						}
					}
					curPackBuf = nextBuf
					curWarmRows = nextRows
					curWarmHasPrev = nextHasPrev
				} else {
					for ry := startRow; ry < pb.height; ry++ {
						if !pb.same[ry] {
							curIdx = pb.rows[rIdx]
							rIdx++
						}
					}
				}
			} else if nextRows > 0 {
				nextBuf := acquirePNGPrevRow((extra + nextRows) * srcRowBytes)
				if nextHasPrev {
					unpackProbeRowToNRGBA(nextBuf.data[:srcRowBytes], startPrevIdx, colors)
				}
				for ry := startRow; ry < pb.height; ry++ {
					if !pb.same[ry] {
						curIdx = pb.rows[rIdx]
						rIdx++
					}
					r := ry - startRow
					dst := nextBuf.data[(extra+r)*srcRowBytes : (extra+r+1)*srcRowBytes]
					if r == 0 && pb.same[ry] && nextHasPrev {
						copy(dst, nextBuf.data[:srcRowBytes])
					} else if r > 0 && pb.same[ry] {
						copy(dst, nextBuf.data[(extra+r-1)*srcRowBytes:(extra+r)*srcRowBytes])
					} else if len(curIdx) == outW {
						unpackProbeRowToNRGBA(dst, curIdx, colors)
					}
				}
				prevWarmBuf = nextBuf
				prevWarmRows = nextRows
				prevWarmHasPrev = nextHasPrev
				prevWarmPremul = false
			}
			prevBandLastIdx = curIdx
			ptSlot := prevTailSlot
			otSlot := &pngTailSlot{}
			prevTailSlot = otSlot
			encWG.Add(1)
			go func(bData pngProbeBand, pBuf *pngPrevRowBuf, wRows int, wHasPrev bool, pt, ot *pngTailSlot, out chan<- pngBandResult) {
				defer func() {
					releasePNGPrevRow(pBuf)
					encWG.Done()
				}()
				var pPack, wPack, wPrevPack []byte
				if pBuf != nil && wRows > 0 {
					if wHasPrev {
						wPrevPack = pBuf.data[:rowLen]
						wPack = pBuf.data[rowLen : (1+wRows)*rowLen]
					} else {
						wPack = pBuf.data[:wRows*rowLen]
					}
					pPack = wPack[(wRows-1)*rowLen : wRows*rowLen]
				}
				st, adler, rawLen, berr := encodePNGProbeBand(pipeCtx, pngOpts.Encoder, &bData, pt, ot, pPack, wPack, wPrevPack, wRows, colors, nil, outW, &streamScan, level, false)
				out <- pngBandResult{state: st, adler: adler, rawLen: rawLen, err: berr}
			}(pb, bandPackBuf, bandWarmRows, bandWarmHasPrev, ptSlot, otSlot, ch)
		}
		probedBands = probedBands[:0]
		return nil
	}
	renderErr := renderBandsPrepared(b, frame, region, space, bandH, nil, renderOpts, func() bool { return !probing && pngWorkers > 1 }, func(bandRect image.Rectangle, band *Surface) error {
		bandOwned := !probing && pngWorkers > 1
		isLast := bandRect.Max.Y >= region.Max.Y
		if probing {
			bandSame := sameSlab[sameOff : sameOff+band.Height]
			rowStart := len(probeRowSlab)
			var aborted bool
			probeRowSlab, aborted = scanner.scanBandToArena(band.Data, outW, band.Height, band.Stride, prevProbeTail, bandSame, &probeArena, probeRowSlab, isGray, probeLimit)
			if !aborted {
				probedBands = append(probedBands, pngProbeBand{
					height: band.Height,
					same:   bandSame,
					rows:   probeRowSlab[rowStart:],
				})
				sameOff += band.Height
				if prevProbeTailBuf == nil {
					prevProbeTailBuf = acquirePNGPrevRow(srcRowBytes)
				}
				copy(prevProbeTailBuf.data[:srcRowBytes], band.Data[(band.Height-1)*band.Stride:(band.Height-1)*band.Stride+srcRowBytes])
				prevProbeTail = prevProbeTailBuf.data[:srcRowBytes]
				return nil
			}
			probing = false
		}
		if !streamActive {
			if err := startStreaming(); err != nil {
				if bandOwned {
					band.Release()
				}
				return err
			}
			if len(probedBands) > 0 {
				colorsCopy := new([256]pngPalEntry)
				*colorsCopy = scanner.colors
				if err := submitProbedBands(colorsCopy); err != nil {
					if bandOwned {
						band.Release()
					}
					return err
				}
			} else {
				probeArena.release()
			}
		}
		return submitStreamBand(band, bandOwned, isLast)
	})
	closePipeline()
	if writeErr != nil {
		return writeErr
	}
	if renderErr != nil {
		return renderErr
	}
	if streamActive {
		if streamEnc != nil {
			enc := streamEnc
			streamEnc = nil
			return enc.Close()
		}
		var adlerBuf [4]byte
		binary.BigEndian.PutUint32(adlerBuf[:], combinedAdler)
		if _, err := iw.Write(adlerBuf[:]); err != nil {
			return err
		}
		if err := iw.flush(); err != nil {
			return err
		}
		iend := [12]byte{0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82}
		_, err = w.Write(iend[:])
		return err
	}
	scan, remap := scanner.finishWithRemap(int64(outW) * int64(outH))
	return encodePNGIndexedBands(ctx, w, probedBands, outW, outH, &scan, &remap, &scanner.colors, pngOpts, pngWorkers)
}

// RenderJPEGContext 通过分带流式渲染直连多核基线JPEG流式编码器输出标准ITU-T T.81 JPEG，支持纯灰直出与不透明SIMD快路径
// 入参: ctx 取消Context, w 目标输出流, scene 不可变场景, width 输出宽度, height 输出高度, renderOpts 渲染选项, jpegOpts JPEG编码选项
// 返回: error 渲染、编码、写入或取消错误
func RenderJPEGContext(ctx context.Context, w io.Writer, scene *Scene, width, height int, renderOpts RenderOptions, jpegOpts JPEGEncodeOptions) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if w == nil {
		return ErrInvalid
	}
	b, region, err := prepareRenderTarget(ctx, width, height, renderOpts, false)
	if err != nil {
		return err
	}
	outW, outH := region.Dx(), region.Dy()
	if outW > 65535 || outH > 65535 {
		return ErrInvalid
	}
	space := renderOpts.ColorSpace
	if sameColorSpace(space, ColorSpace{}) {
		space = SRGB()
	}
	frame, err := prepareRenderFrame(b, scene, region, PixelRGBA8Premul, space, renderOpts, true)
	if err != nil {
		return err
	}
	defer frame.release()
	opaque := frameIsOpaque(frame, region, PixelRGBA8Premul, space, renderOpts.HDRPeakNits)
	encOpts := jpegOpts
	if encOpts.Workers <= 0 && renderOpts.Workers > 0 {
		encOpts.Workers = min(renderOpts.Workers, 8)
	}
	if opaque {
		encOpts.Background = nil
	}
	bg := makeJPEGBgSpec(encOpts.Background)
	isGray := frame.isGray && (!bg.enabled || (bg.r == bg.g && bg.g == bg.b))
	enc, err := NewJPEGStreamEncoder(w, outW, outH, encOpts)
	if err != nil {
		return err
	}
	bandH := renderOpts.BandHeight
	if bandH > 0 {
		bandH = alignBandHeight(bandH, outH)
	} else {
		bandH = defaultBandHeight(outW, outH, 1)
	}
	err = renderBandsPrepared(b, frame, region, space, bandH, nil, renderOpts, nil, func(_ image.Rectangle, band *Surface) error {
		if isGray {
			return enc.WriteRGBAGrayRows(ctx, band.Data, band.Stride, band.Height, true)
		}
		return enc.WriteRGBARows(ctx, band.Data, band.Stride, band.Height, true)
	})
	if err != nil {
		_ = enc.Close()
		return err
	}
	return enc.Close()
}

// renderBandsPrepared 复用已编译帧数据按定高或自适应条带流式渲染，owned回调返回true时动态移交独立池化Surface所有权消除外部拷贝
// 入参: b 预算跟踪器, frame 已编译帧数据, region 渲染视口, space 目标色彩空间, bandH 默认对齐条带高度, nextBandH 可选动态条带高度回调, opts 渲染选项, owned 可选动态所有权判定回调, onBand 条带回调
// 返回: error 渲染、回调或取消错误
func renderBandsPrepared(b *budget, frame *preparedRenderFrame, region image.Rectangle, space ColorSpace, bandH int, nextBandH func() int, opts RenderOptions, owned func() bool, onBand func(bandRect image.Rectangle, band *Surface) error) error {
	frameOpaque := frameIsOpaque(frame, region, PixelRGBA8Premul, space, opts.HDRPeakNits)
	wantOwned := func() bool {
		return owned != nil && owned()
	}
	if len(frame.ops) == 0 {
		var shared *Surface
		var sharedBytes int64
		defer func() {
			if shared != nil {
				shared.Release()
				b.releaseMemory(sharedBytes)
			}
		}()
		for y0 := region.Min.Y; y0 < region.Max.Y; {
			if err := b.checkContext(); err != nil {
				return err
			}
			stepH := bandH
			if nextBandH != nil {
				stepH = nextBandH()
			}
			y1 := min(y0+stepH, region.Max.Y)
			curH := y1 - y0
			curOwned := wantOwned()
			var curBand *Surface
			var curMem int64
			if curOwned {
				if shared != nil {
					shared.Release()
					b.releaseMemory(sharedBytes)
					shared = nil
					sharedBytes = 0
				}
				var ok bool
				curMem, ok = checkedSurfaceMemBytes(region.Dx(), curH, PixelRGBA8Premul)
				if !ok {
					return ErrLimit
				}
				if err := b.addMemory(curMem); err != nil {
					return err
				}
				var berr error
				curBand, berr = acquireSurfaceRaw(region.Dx(), curH, PixelRGBA8Premul, space)
				if berr != nil {
					b.releaseMemory(curMem)
					return berr
				}
				curBand.Opaque = frameOpaque
			} else {
				if shared == nil {
					var ok bool
					sharedBytes, ok = checkedSurfaceMemBytes(region.Dx(), bandH, PixelRGBA8Premul)
					if !ok {
						return ErrLimit
					}
					if err := b.addMemory(sharedBytes); err != nil {
						return err
					}
					var berr error
					shared, berr = acquireSurfaceRaw(region.Dx(), bandH, PixelRGBA8Premul, space)
					if berr != nil {
						b.releaseMemory(sharedBytes)
						return berr
					}
				}
				cb := Surface{
					Width:    region.Dx(),
					Height:   curH,
					Stride:   shared.Stride,
					Channels: 4,
					Format:   PixelRGBA8Premul,
					Space:    space,
					Opaque:   frameOpaque,
					Data:     shared.Data[:curH*shared.Stride],
				}
				curBand = &cb
			}
			if frame.hasBg {
				curBand.Clear(frame.bgEncoded)
			} else {
				clear(curBand.Data)
			}
			err := onBand(image.Rect(region.Min.X, y0, region.Max.X, y1), curBand)
			if curOwned {
				b.releaseMemory(curMem)
			}
			if err != nil {
				return err
			}
			y0 = y1
		}
		return nil
	}
	if frame.hasGlobalFilter {
		fullBytes, ok := checkedSurfaceMemBytes(region.Dx(), region.Dy(), PixelRGBA8Premul)
		if !ok {
			return ErrLimit
		}
		if b.limits.MaxMemoryBytes > 0 {
			minFilterExtra, extraOK := estimateGlobalFilterMinExtraBytes(frame, region, PixelRGBA8Premul)
			if !extraOK || fullBytes > math.MaxInt64-minFilterExtra {
				return ErrLimit
			}
			need := fullBytes + minFilterExtra
			if b.limits.MaxMemoryBytes < need || b.mem.Load() > b.limits.MaxMemoryBytes-need {
				return ErrLimit
			}
		}
		if err := b.addMemory(fullBytes); err != nil {
			return err
		}
		defer b.releaseMemory(fullBytes)
		full, ferr := acquireSurfaceRaw(region.Dx(), region.Dy(), PixelRGBA8Premul, space)
		if ferr != nil {
			return ferr
		}
		defer full.Release()
		if frame.hasBg {
			full.Clear(frame.bgEncoded)
		} else {
			clear(full.Data)
		}
		ws := acquireTileWorkspace()
		err := renderTile(b, ws, frame.ops, &frame.arena, []tileOpSpan{{start: 0, end: len(frame.ops)}}, full, region.Min, region, region, -1, opts)
		releaseTileWorkspace(ws)
		if err != nil {
			return err
		}
		for y0 := region.Min.Y; y0 < region.Max.Y; {
			if err := b.checkContext(); err != nil {
				return err
			}
			stepH := bandH
			if nextBandH != nil {
				stepH = nextBandH()
			}
			y1 := min(y0+stepH, region.Max.Y)
			curH := y1 - y0
			off := (y0 - region.Min.Y) * full.Stride
			curOwned := wantOwned()
			var curBand *Surface
			var curMem int64
			if curOwned {
				var bok bool
				curMem, bok = checkedSurfaceMemBytes(region.Dx(), curH, PixelRGBA8Premul)
				if !bok {
					return ErrLimit
				}
				if err := b.addMemory(curMem); err != nil {
					return err
				}
				var berr error
				curBand, berr = acquireSurfaceRaw(region.Dx(), curH, PixelRGBA8Premul, space)
				if berr != nil {
					b.releaseMemory(curMem)
					return berr
				}
				curBand.Opaque = frameOpaque
				copy(curBand.Data, full.Data[off:off+curH*full.Stride])
			} else {
				cb := Surface{
					Width:    region.Dx(),
					Height:   curH,
					Stride:   full.Stride,
					Channels: 4,
					Format:   PixelRGBA8Premul,
					Space:    space,
					Opaque:   frameOpaque,
					Data:     full.Data[off : off+curH*full.Stride],
				}
				curBand = &cb
			}
			err := onBand(image.Rect(region.Min.X, y0, region.Max.X, y1), curBand)
			if curOwned {
				b.releaseMemory(curMem)
			}
			if err != nil {
				return err
			}
			y0 = y1
		}
		return nil
	}
	var shared *Surface
	var sharedBytes int64
	defer func() {
		if shared != nil {
			shared.Release()
			b.releaseMemory(sharedBytes)
		}
	}()
	ensureShared := func() error {
		if shared != nil {
			return nil
		}
		var ok bool
		sharedBytes, ok = checkedSurfaceMemBytes(region.Dx(), bandH, PixelRGBA8Premul)
		if !ok {
			return ErrLimit
		}
		if err := b.addMemory(sharedBytes); err != nil {
			return err
		}
		var berr error
		shared, berr = acquireSurfaceRaw(region.Dx(), bandH, PixelRGBA8Premul, space)
		if berr != nil {
			b.releaseMemory(sharedBytes)
			return berr
		}
		return nil
	}
	workers := opts.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	bandTileRows := max(bandH/tileSize, 1)
	maxTileRows := bandTileRows
	if nextBandH != nil {
		maxTileRows = max(maxTileRows, 6)
	}
	cols := frame.cols
	execTile := func(ws *tileWorkspace, curBand *Surface, bandOrigin image.Point, ti int, bandCleared bool) error {
		if bandCleared && len(frame.bins[ti]) == 0 {
			return nil
		}
		tx, ty := ti%cols, ti/cols
		tileRect := makeTileRect(region, tx, ty)
		if !bandCleared && frame.coverStart[ti] < 0 {
			localTile := tileRect.Sub(bandOrigin)
			if frame.hasBg {
				clearSurfaceRegionEncoded(curBand, localTile, frame.bgEncoded)
			} else {
				clearSurfaceRegionEncoded(curBand, localTile, Transparent)
			}
		}
		if len(frame.bins[ti]) == 0 {
			return nil
		}
		return renderTile(b, ws, frame.ops, &frame.arena, frame.bins[ti], curBand, bandOrigin, region, tileRect, ty, opts)
	}
	prepareBandClear := func(curBand *Surface, tileStart, bandTiles int) bool {
		needClear := 0
		for k := range bandTiles {
			if frame.coverStart[tileStart+k] < 0 {
				needClear++
			}
		}
		if needClear*10 <= bandTiles*6 {
			return false
		}
		if frame.hasBg {
			curBand.Clear(frame.bgEncoded)
		} else {
			clear(curBand.Data)
		}
		return true
	}
	poolWorkers := min(workers, maxTileRows*cols)
	if poolWorkers <= 1 {
		ws := acquireTileWorkspace()
		defer releaseTileWorkspace(ws)
		for ty0 := 0; ty0 < frame.rows; {
			if err := b.checkContext(); err != nil {
				return err
			}
			curTileRows := bandTileRows
			if nextBandH != nil {
				curTileRows = max(nextBandH()/tileSize, 1)
			}
			ty1 := min(ty0+curTileRows, frame.rows)
			bandY0 := region.Min.Y + ty0*tileSize
			bandY1 := min(region.Min.Y+ty1*tileSize, region.Max.Y)
			curH := bandY1 - bandY0
			bandRect := image.Rect(region.Min.X, bandY0, region.Max.X, bandY1)
			curOwned := wantOwned()
			var curBand *Surface
			var curMem int64
			if curOwned {
				if shared != nil {
					shared.Release()
					b.releaseMemory(sharedBytes)
					shared = nil
					sharedBytes = 0
				}
				var ok bool
				curMem, ok = checkedSurfaceMemBytes(region.Dx(), curH, PixelRGBA8Premul)
				if !ok {
					return ErrLimit
				}
				if err := b.addMemory(curMem); err != nil {
					return err
				}
				var berr error
				curBand, berr = acquireSurfaceRaw(region.Dx(), curH, PixelRGBA8Premul, space)
				if berr != nil {
					b.releaseMemory(curMem)
					return berr
				}
				curBand.Opaque = frameOpaque
			} else {
				if err := ensureShared(); err != nil {
					return err
				}
				cb := Surface{
					Width:    region.Dx(),
					Height:   curH,
					Stride:   shared.Stride,
					Channels: 4,
					Format:   PixelRGBA8Premul,
					Space:    space,
					Opaque:   frameOpaque,
					Data:     shared.Data[:curH*shared.Stride],
				}
				curBand = &cb
			}
			tileStart := ty0 * cols
			bandTiles := (ty1 - ty0) * cols
			bandCleared := prepareBandClear(curBand, tileStart, bandTiles)
			for k := range bandTiles {
				if err := execTile(ws, curBand, bandRect.Min, tileStart+k, bandCleared); err != nil {
					if curOwned {
						curBand.Release()
						b.releaseMemory(curMem)
					}
					return err
				}
			}
			err := onBand(bandRect, curBand)
			if curOwned {
				b.releaseMemory(curMem)
			}
			if err != nil {
				return err
			}
			ty0 = ty1
		}
		return nil
	}
	useDoubleBuf := owned == nil && poolWorkers > 1 && nextBandH == nil && frame.rows > bandTileRows
	var sb1 *Surface
	if useDoubleBuf {
		if err := ensureShared(); err != nil {
			return err
		}
		if err := b.addMemory(sharedBytes); err != nil {
			useDoubleBuf = false
		} else {
			var berr error
			sb1, berr = acquireSurfaceRaw(region.Dx(), bandH, PixelRGBA8Premul, space)
			if berr != nil {
				b.releaseMemory(sharedBytes)
				return berr
			}
			defer b.releaseMemory(sharedBytes)
			defer sb1.Release()
		}
	}
	if useDoubleBuf {
		type bandDone struct {
			rect   image.Rectangle
			surf   *Surface
			bufIdx int
			err    error
			pan    any
		}
		sharedBufs := [2]*Surface{shared, sb1}
		freeCh := make(chan int, 2)
		freeCh <- 0
		freeCh <- 1
		batchCh := make(chan *bandBatch, poolWorkers)
		var poolWG sync.WaitGroup
		poolWG.Add(poolWorkers)
		for range poolWorkers {
			go func() {
				defer poolWG.Done()
				ws := acquireTileWorkspace()
				defer releaseTileWorkspace(ws)
				for batch := range batchCh {
					func() {
						defer func() {
							if pv := recover(); pv != nil {
								batch.errOnce.Do(func() { batch.panicVal = pv })
							}
							batch.wg.Done()
						}()
						for {
							k := int(batch.nextTask.Add(1) - 1)
							if k >= batch.bandTiles || b.checkContext() != nil {
								break
							}
							if rerr := execTile(ws, batch.curBand, batch.bandRect.Min, batch.tileStart+k, batch.bandCleared); rerr != nil {
								batch.errOnce.Do(func() { batch.firstErr = rerr })
								break
							}
						}
					}()
				}
			}()
		}
		doneCh := make(chan bandDone, 1)
		stopCh := make(chan struct{})
		var prodWG sync.WaitGroup
		prodWG.Add(1)
		go func() {
			defer func() {
				close(doneCh)
				prodWG.Done()
			}()
			var batch bandBatch
			for ty0 := 0; ty0 < frame.rows; {
				select {
				case <-stopCh:
					return
				default:
				}
				if err := b.checkContext(); err != nil {
					select {
					case doneCh <- bandDone{err: err}:
					case <-stopCh:
					}
					return
				}
				ty1 := min(ty0+bandTileRows, frame.rows)
				bandY0 := region.Min.Y + ty0*tileSize
				bandY1 := min(region.Min.Y+ty1*tileSize, region.Max.Y)
				curH := bandY1 - bandY0
				bandRect := image.Rect(region.Min.X, bandY0, region.Max.X, bandY1)
				var bufIdx int
				select {
				case bufIdx = <-freeCh:
				case <-stopCh:
					return
				}
				sb := sharedBufs[bufIdx]
				cb := Surface{
					Width:    region.Dx(),
					Height:   curH,
					Stride:   sb.Stride,
					Channels: 4,
					Format:   PixelRGBA8Premul,
					Space:    space,
					Opaque:   frameOpaque,
					Data:     sb.Data[:curH*sb.Stride],
				}
				curBand := &cb
				tileStart := ty0 * cols
				bandTiles := (ty1 - ty0) * cols
				bandCleared := prepareBandClear(curBand, tileStart, bandTiles)
				active := min(poolWorkers, bandTiles)
				batch.curBand = curBand
				batch.bandRect = bandRect
				batch.tileStart = tileStart
				batch.bandTiles = bandTiles
				batch.bandCleared = bandCleared
				batch.nextTask.Store(0)
				batch.firstErr = nil
				batch.panicVal = nil
				batch.errOnce = sync.Once{}
				batch.wg.Add(active)
				for range active {
					batchCh <- &batch
				}
				batch.wg.Wait()
				if batch.panicVal != nil {
					select {
					case doneCh <- bandDone{pan: batch.panicVal}:
					case <-stopCh:
					}
					return
				}
				if batch.firstErr != nil {
					select {
					case doneCh <- bandDone{err: batch.firstErr}:
					case <-stopCh:
					}
					return
				}
				if err := b.checkContext(); err != nil {
					select {
					case doneCh <- bandDone{err: err}:
					case <-stopCh:
					}
					return
				}
				select {
				case doneCh <- bandDone{rect: bandRect, surf: curBand, bufIdx: bufIdx}:
				case <-stopCh:
					return
				}
				ty0 = ty1
			}
		}()
		stopped := false
		stopProd := func() {
			if stopped {
				return
			}
			stopped = true
			close(stopCh)
			for range doneCh {
			}
			prodWG.Wait()
			close(batchCh)
			poolWG.Wait()
		}
		defer stopProd()
		for item := range doneCh {
			if item.pan != nil {
				stopProd()
				panic(item.pan)
			}
			if item.err != nil {
				return item.err
			}
			err := onBand(item.rect, item.surf)
			freeCh <- item.bufIdx
			if err != nil {
				return err
			}
		}
		return nil
	}
	batchCh := make(chan *bandBatch, poolWorkers)
	var poolWG sync.WaitGroup
	poolWG.Add(poolWorkers)
	for range poolWorkers {
		go func() {
			defer poolWG.Done()
			ws := acquireTileWorkspace()
			defer releaseTileWorkspace(ws)
			for batch := range batchCh {
				func() {
					defer func() {
						if pv := recover(); pv != nil {
							batch.errOnce.Do(func() { batch.panicVal = pv })
						}
						batch.wg.Done()
					}()
					for {
						k := int(batch.nextTask.Add(1) - 1)
						if k >= batch.bandTiles || b.checkContext() != nil {
							break
						}
						if rerr := execTile(ws, batch.curBand, batch.bandRect.Min, batch.tileStart+k, batch.bandCleared); rerr != nil {
							batch.errOnce.Do(func() { batch.firstErr = rerr })
							break
						}
					}
				}()
			}
		}()
	}
	defer func() {
		close(batchCh)
		poolWG.Wait()
	}()
	var batch bandBatch
	for ty0 := 0; ty0 < frame.rows; {
		if err := b.checkContext(); err != nil {
			return err
		}
		curTileRows := bandTileRows
		if nextBandH != nil {
			curTileRows = max(nextBandH()/tileSize, 1)
		}
		ty1 := min(ty0+curTileRows, frame.rows)
		bandY0 := region.Min.Y + ty0*tileSize
		bandY1 := min(region.Min.Y+ty1*tileSize, region.Max.Y)
		curH := bandY1 - bandY0
		bandRect := image.Rect(region.Min.X, bandY0, region.Max.X, bandY1)
		curOwned := wantOwned()
		var curBand *Surface
		var curMem int64
		if curOwned {
			if shared != nil {
				shared.Release()
				b.releaseMemory(sharedBytes)
				shared = nil
				sharedBytes = 0
			}
			var ok bool
			curMem, ok = checkedSurfaceMemBytes(region.Dx(), curH, PixelRGBA8Premul)
			if !ok {
				return ErrLimit
			}
			if err := b.addMemory(curMem); err != nil {
				return err
			}
			var berr error
			curBand, berr = acquireSurfaceRaw(region.Dx(), curH, PixelRGBA8Premul, space)
			if berr != nil {
				b.releaseMemory(curMem)
				return berr
			}
			curBand.Opaque = frameOpaque
		} else {
			if err := ensureShared(); err != nil {
				return err
			}
			cb := Surface{
				Width:    region.Dx(),
				Height:   curH,
				Stride:   shared.Stride,
				Channels: 4,
				Format:   PixelRGBA8Premul,
				Space:    space,
				Opaque:   frameOpaque,
				Data:     shared.Data[:curH*shared.Stride],
			}
			curBand = &cb
		}
		tileStart := ty0 * cols
		bandTiles := (ty1 - ty0) * cols
		bandCleared := prepareBandClear(curBand, tileStart, bandTiles)
		active := min(poolWorkers, bandTiles)
		batch.curBand = curBand
		batch.bandRect = bandRect
		batch.tileStart = tileStart
		batch.bandTiles = bandTiles
		batch.bandCleared = bandCleared
		batch.nextTask.Store(0)
		batch.firstErr = nil
		batch.panicVal = nil
		batch.errOnce = sync.Once{}
		batch.wg.Add(active)
		for range active {
			batchCh <- &batch
		}
		batch.wg.Wait()
		if batch.panicVal != nil {
			if curOwned {
				curBand.Release()
				b.releaseMemory(curMem)
			}
			panic(batch.panicVal)
		}
		if batch.firstErr != nil {
			if curOwned {
				curBand.Release()
				b.releaseMemory(curMem)
			}
			return batch.firstErr
		}
		if err := b.checkContext(); err != nil {
			if curOwned {
				curBand.Release()
				b.releaseMemory(curMem)
			}
			return err
		}
		err := onBand(bandRect, curBand)
		if curOwned {
			b.releaseMemory(curMem)
		}
		if err != nil {
			return err
		}
		ty0 = ty1
	}
	return nil
}

// prepareRenderFrame 从帧池复用并编译展平场景至紧凑热头与SoA冷仓库、并发展开描边、按需帧级展平跨瓦片路径、完成静态灰阶判定与瓦片分桶
// 入参: b 预算跟踪器, scene 不可变场景, region 渲染视口, format 目标像素格式, space 目标色彩空间, opts 渲染选项, forceBins 是否强制执行瓦片分桶
// 返回: *preparedRenderFrame 池化帧级只读渲染数据（调用方须调用release归还）, error 编译或取消错误
func prepareRenderFrame(b *budget, scene *Scene, region image.Rectangle, format PixelFormat, space ColorSpace, opts RenderOptions, forceBins bool) (*preparedRenderFrame, error) {
	frame := renderFramePool.Get().(*preparedRenderFrame)
	frame.hasGlobalFilter = false
	frame.isGray = false
	frame.cols = 0
	frame.rows = 0
	frame.hasBg = false
	frame.bgEncoded = Color{}
	if opts.Background != nil {
		frame.hasBg = true
		frame.bgEncoded = encodeColorForSpace(*opts.Background, space)
	}
	if scene == nil || scene.Empty() {
		frame.isGray = frameIsStaticGray(frame, space)
		return frame, nil
	}
	rootMat := normalizeMatrix(opts.Transform)
	tol := opts.Tolerance
	if tol <= 0 {
		tol = 0.25
	}
	workers := opts.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	glyphCache := opts.GlyphCache
	if glyphCache == nil {
		glyphCache = DefaultGlyphCache()
	}
	ops := frame.ops[:0]
	if cap(ops) < len(scene.ops) {
		ops = make([]compiledOp, 0, len(scene.ops))
	}
	needPaths := len(scene.fills) + len(scene.strokeOps)
	if cap(frame.arena.paths) < needPaths {
		frame.arena.paths = make([]compiledPathData, 0, needPaths)
	}
	if cap(frame.arena.images) < len(scene.images) {
		frame.arena.images = make([]compiledImageData, 0, len(scene.images))
	}
	if cap(frame.arena.layers) < len(scene.layers) {
		frame.arena.layers = make([]compiledLayerData, 0, len(scene.layers))
	}
	if cap(frame.arena.glyphs) < len(scene.glyphRuns) {
		frame.arena.glyphs = make([]compiledGlyphData, 0, len(scene.glyphRuns))
	}
	if cap(frame.strokeJobs) < len(scene.strokeOps) {
		frame.strokeJobs = make([]strokeCompileJob, 0, len(scene.strokeOps))
	}
	ws := acquireTileWorkspace()
	st := sceneCompileState{
		b:           b,
		tol:         tol,
		format:      format,
		space:       space,
		hdrPeakNits: opts.HDRPeakNits,
		fastGrad:    format == PixelRGBA8Premul && space.IsSRGB(),
		parallel:    workers > 1,
		glyphCache:  glyphCache,
		ws:          ws,
		gradEntries: frame.gradEntries[:0],
		gradByPtr:   frame.gradByPtr,
		gradByHash:  frame.gradByHash,
		out:         ops,
		arena:       &frame.arena,
		strokeJobs:  frame.strokeJobs[:0],
		coldJobs:    frame.coldJobs[:0],
		coldRefs:    frame.coldRefs[:0],
		coldBatches: frame.coldBatches[:0],
		coldByKey:   frame.coldByKey,
	}
	err := compileSceneOps(&st, scene, rootMat, 0, 0)
	releaseTileWorkspace(ws)
	ops = st.out
	strokeJobs := st.strokeJobs
	frame.ops = ops
	frame.strokeJobs = strokeJobs
	frame.gradEntries = st.gradEntries
	frame.gradByPtr = st.gradByPtr
	frame.gradByHash = st.gradByHash
	frame.coldJobs = st.coldJobs
	frame.coldRefs = st.coldRefs
	frame.coldBatches = st.coldBatches
	frame.coldByKey = st.coldByKey
	if err != nil {
		frame.release()
		return nil, err
	}
	if len(st.coldJobs) > 0 {
		if err := runColdGlyphJobs(b, ops, &frame.arena, glyphCache, st.coldJobs, st.coldRefs, st.coldBatches, workers); err != nil {
			frame.release()
			return nil, err
		}
	}
	ops = foldSingleOpBlendLayers(ops, &frame.arena, strokeJobs)
	frame.ops = ops
	if len(strokeJobs) > 0 {
		if err := runStrokeJobs(b, ops, &frame.arena, strokeJobs, workers); err != nil {
			frame.release()
			return nil, err
		}
	}
	if len(ops) == 0 {
		frame.isGray = frameIsStaticGray(frame, space)
		return frame, nil
	}
	regionBounds := Rect{
		Min: Point{X: float64(region.Min.X), Y: float64(region.Min.Y)},
		Max: Point{X: float64(region.Max.X), Y: float64(region.Max.Y)},
	}
	computeLayerBounds(ops, &frame.arena, regionBounds)
	for i := range ops {
		if ops[i].op == opDrawImage || ops[i].op == opDrawMask {
			img := &frame.arena.images[ops[i].dataIdx]
			img.imgPlan = compileAxisAlignedImagePlan(b, img, ops[i].flags&opFlagHasInv != 0, ops[i].pxBounds, region)
		}
	}
	const maxTileFilterHalo = 64
	hasGlobalFilter := false
	var haloArr [32]int
	haloStack := haloArr[:0]
	curHalo := 0
	for i := range ops {
		switch ops[i].op {
		case opPushLayer:
			l := &frame.arena.layers[ops[i].dataIdx].layer
			if !isPointFilter(l.BackdropFilter) || !blendPreservesZeroSrc(l.Blend) {
				hasGlobalFilter = true
				break
			}
			fm, ok := filterLocalMargin(l.Filter)
			if !ok {
				hasGlobalFilter = true
				break
			}
			if fm > 0 {
				if !isZeroPreservingLocalFilter(l.Filter) || l.BackdropFilter != nil || ops[i].flags&opFlagNeedsBackdrop != 0 || (l.Knockout && !l.Isolated) || curHalo+fm > maxTileFilterHalo {
					hasGlobalFilter = true
					break
				}
			}
			haloStack = append(haloStack, fm)
			curHalo += fm
		case opPopLayer:
			if n := len(haloStack); n > 0 {
				curHalo -= haloStack[n-1]
				haloStack = haloStack[:n-1]
			}
		}
		if hasGlobalFilter {
			break
		}
	}
	frame.hasGlobalFilter = hasGlobalFilter
	frame.isGray = frameIsStaticGray(frame, space)
	if !hasGlobalFilter && (forceBins || region.Dx() > tileSize || region.Dy() > tileSize) {
		frame.cols = (region.Dx() + tileSize - 1) / tileSize
		frame.rows = (region.Dy() + tileSize - 1) / tileSize
		flatJobs := frame.flatJobs[:0]
		for i := range ops {
			cmd := &ops[i]
			switch cmd.op {
			case opFill:
				if cmd.flags&opFlagIsRect != 0 && cmd.paintIdx < 0 {
					continue
				}
				pd := &frame.arena.paths[cmd.dataIdx]
				if pd.path.Empty() || (!pd.path.hasCurves() && pd.matrix.IsAffine()) {
					continue
				}
				clipped := cmd.pxBounds.Intersect(region)
				if clipped.Empty() {
					continue
				}
				tx0 := (clipped.Min.X - region.Min.X) / tileSize
				tx1 := (clipped.Max.X - 1 - region.Min.X) / tileSize
				ty0 := (clipped.Min.Y - region.Min.Y) / tileSize
				ty1 := (clipped.Max.Y - 1 - region.Min.Y) / tileSize
				if (tx1-tx0+1)*(ty1-ty0+1) > 1 {
					flatJobs = append(flatJobs, flatCompileJob{idx: cmd.dataIdx})
				}
			case opPushLayer:
				ld := &frame.arena.layers[cmd.dataIdx]
				if ld.layer.Clip.Empty() || ld.hasClipAxis || ld.hasClipFloat || (!ld.layer.Clip.hasCurves() && ld.matrix.IsAffine()) {
					continue
				}
				clipped := ld.clipBounds.Intersect(region)
				if clipped.Empty() {
					continue
				}
				tx0 := (clipped.Min.X - region.Min.X) / tileSize
				tx1 := (clipped.Max.X - 1 - region.Min.X) / tileSize
				ty0 := (clipped.Min.Y - region.Min.Y) / tileSize
				ty1 := (clipped.Max.Y - 1 - region.Min.Y) / tileSize
				if (tx1-tx0+1)*(ty1-ty0+1) > 1 {
					flatJobs = append(flatJobs, flatCompileJob{idx: cmd.dataIdx, isLayer: true})
				}
			}
		}
		frame.flatJobs = flatJobs
		if len(flatJobs) > 0 {
			runFlat := func(job flatCompileJob) error {
				if job.isLayer {
					ld := &frame.arena.layers[job.idx]
					fp, err := compileFlatPathBudget(b, ld.layer.Clip, ld.matrix, region, tol)
					if err != nil {
						return err
					}
					ld.clipFlat = fp
					return nil
				}
				pd := &frame.arena.paths[job.idx]
				fp, err := compileFlatPathBudget(b, pd.path, pd.matrix, region, tol)
				if err != nil {
					return err
				}
				pd.flatPath = fp
				return nil
			}
			if workers <= 1 || len(flatJobs) < 8 {
				for _, job := range flatJobs {
					if err := runFlat(job); err != nil {
						frame.release()
						return nil, err
					}
				}
			} else {
				fw := min(workers, len(flatJobs))
				var nextFlat atomic.Int32
				var firstErr error
				var errOnce sync.Once
				var fwg sync.WaitGroup
				fwg.Add(fw)
				for range fw {
					go func() {
						defer fwg.Done()
						for {
							k := int(nextFlat.Add(1) - 1)
							if k >= len(flatJobs) || b.checkContext() != nil {
								return
							}
							if err := runFlat(flatJobs[k]); err != nil {
								errOnce.Do(func() { firstErr = err })
								return
							}
						}
					}()
				}
				fwg.Wait()
				if firstErr != nil {
					frame.release()
					return nil, firstErr
				}
				if err := b.checkContext(); err != nil {
					frame.release()
					return nil, err
				}
			}
		}
		binTileOps(frame, region, format, space, opts.HDRPeakNits)
	}
	return frame, nil
}

// frameIsOpaque 静态判断已编译帧在指定视口与格式下渲染结果是否必然全不透明
// 入参: frame 已编译帧数据, region 渲染视口, format 目标像素格式, space 目标色彩空间, hdrPeakNits HDR峰值亮度
// 返回: bool 结果是否必然全不透明
func frameIsOpaque(frame *preparedRenderFrame, region image.Rectangle, format PixelFormat, space ColorSpace, hdrPeakNits float64) bool {
	if len(frame.ops) == 0 {
		return frame.hasBg && colorOpaqueForFormat(frame.bgEncoded, format)
	}
	if !opsPreserveOpaque(frame.ops, &frame.arena) {
		return false
	}
	bgOpaque := frame.hasBg && colorOpaqueForFormat(frame.bgEncoded, format)
	return bgOpaque || opsHasFullOpaqueCover(frame.ops, &frame.arena, region, format, space, hdrPeakNits)
}

// colorIsGray 判断单色三通道是否严格相等（无彩色分量）
// 入参: c 颜色值
// 返回: bool 是否为灰阶色
func colorIsGray(c Color) bool {
	return c.R == c.G && c.G == c.B
}

// packedRGBAGray 判断小端打包RGBA8像素RGB三通道是否严格相等
// 入参: px 小端打包像素值
// 返回: bool 是否为灰阶像素
func packedRGBAGray(px uint32) bool {
	r := px & 0xFF
	g := (px >> 8) & 0xFF
	b := (px >> 16) & 0xFF
	return r == g && g == b
}

// frameIsStaticGray 对整帧背景与全部已编译命令执行O(ops)静态色彩判定，仅当必然无彩色像素时返回true
// 入参: frame 已编译帧数据, space 目标色彩空间
// 返回: bool 是否满足静态无损灰阶判定
func frameIsStaticGray(frame *preparedRenderFrame, space ColorSpace) bool {
	if !space.IsSRGB() && !space.IsLinear() {
		return false
	}
	if frame.hasBg && !colorIsGray(frame.bgEncoded) {
		return false
	}
	arena := &frame.arena
	for i := range frame.ops {
		cmd := &frame.ops[i]
		switch cmd.op {
		case opFill, opDrawMask, opDrawGlyphRun:
			if cmd.op == opDrawGlyphRun {
				gd := &arena.glyphs[cmd.dataIdx]
				if gd.glyphStart == gd.glyphEnd {
					continue
				}
			}
			if cmd.paintIdx < 0 {
				if !colorIsGray(cmd.solidColor) {
					return false
				}
				continue
			}
			pd := &arena.paints[cmd.paintIdx]
			switch pd.paint.Kind {
			case PaintSolid:
				if !colorIsGray(pd.paint.Color) {
					return false
				}
			case PaintLinear, PaintRadial, PaintSweep:
				if pd.gradLUT != nil {
					for _, px := range pd.gradLUT {
						if !packedRGBAGray(px) {
							return false
						}
					}
					if cmd.flags&opFlagGradHasBg != 0 && !packedRGBAGray(pd.gradBgPx) {
						return false
					}
				} else if pd.paint.Gradient != nil && pd.paint.Gradient.Sample == nil {
					for _, st := range pd.paint.Gradient.Stops {
						if !colorIsGray(st.Color) {
							return false
						}
					}
					if pd.paint.Gradient.Background != nil && !colorIsGray(*pd.paint.Gradient.Background) {
						return false
					}
				} else {
					return false
				}
			case PaintImage:
				if pd.paint.Image == nil {
					continue
				}
				if pd.paint.Image.AlphaMask {
					if !colorIsGray(pd.paint.Image.MaskColor) {
						return false
					}
					continue
				}
				s := pd.paint.Image.Surface
				if s != nil && (s.Format != PixelGray1 && s.Format != PixelGray8 && s.Format != PixelGray16 && s.Format != PixelAlpha8 || s.Space.Transform != nil) {
					return false
				}
			default:
				return false
			}
		case opDrawImage:
			s := arena.images[cmd.dataIdx].surface
			if s != nil && (s.Format != PixelGray1 && s.Format != PixelGray8 && s.Format != PixelGray16 && s.Format != PixelAlpha8 || s.Space.Transform != nil) {
				return false
			}
		case opPushLayer:
			l := &arena.layers[cmd.dataIdx].layer
			if l.Filter != nil || l.BackdropFilter != nil {
				return false
			}
		}
	}
	return true
}

// foldSingleOpBlendLayers 原地将仅包裹单个图元且仅含混合模式的图层折叠为单图元直绘，消除多余离屏与切片分配
// 入参: ops 展平后的命令列表, arena 冷数据仓库, jobs 待展开描边任务列表
// 返回: []compiledOp 折叠后的命令列表
func foldSingleOpBlendLayers(ops []compiledOp, arena *compiledOpArena, jobs []strokeCompileJob) []compiledOp {
	if len(ops) < 3 {
		return ops
	}
	hasFold := false
	for i := 0; i+2 < len(ops); i++ {
		if isSingleOpBlendLayer(ops, arena, i) {
			hasFold = true
			break
		}
	}
	if !hasFold {
		return ops
	}
	var oldToNew []int
	var oldToNewBuf [256]int
	if len(jobs) > 0 {
		if len(ops) <= len(oldToNewBuf) {
			oldToNew = oldToNewBuf[:len(ops)]
		} else {
			oldToNew = make([]int, len(ops))
		}
	}
	w := 0
	for i := 0; i < len(ops); i++ {
		if i+2 < len(ops) && isSingleOpBlendLayer(ops, arena, i) {
			child := ops[i+1]
			child.blend = arena.layers[ops[i].dataIdx].layer.Blend
			if oldToNew != nil {
				oldToNew[i+1] = w
			}
			ops[w] = child
			w++
			i += 2
			continue
		}
		if oldToNew != nil {
			oldToNew[i] = w
		}
		ops[w] = ops[i]
		w++
	}
	if oldToNew != nil {
		for i := range jobs {
			jobs[i].opIdx = oldToNew[jobs[i].opIdx]
		}
	}
	return ops[:w]
}

// isSingleOpBlendLayer 检查索引i处是否为可无损折叠为单图元直绘的纯混合图层
// 入参: ops 命令列表, arena 冷数据仓库, i 起始索引
// 返回: bool 是否满足折叠条件
func isSingleOpBlendLayer(ops []compiledOp, arena *compiledOpArena, i int) bool {
	if ops[i].op != opPushLayer || ops[i+2].op != opPopLayer {
		return false
	}
	childOp := ops[i+1].op
	if childOp != opFill && childOp != opDrawImage && childOp != opDrawMask {
		if childOp != opDrawGlyphRun {
			return false
		}
		gd := &arena.glyphs[ops[i+1].dataIdx]
		if gd.glyphEnd-gd.glyphStart > 1 {
			return false
		}
	}
	if ops[i+1].blend != BlendNormal {
		return false
	}
	l := &arena.layers[ops[i].dataIdx].layer
	return l.Blend != BlendNormal && blendPreservesZeroSrc(l.Blend) && l.Clip.Empty() && l.effectiveOpacity() == 1 && l.Mask == nil && l.Filter == nil && l.BackdropFilter == nil && !l.Knockout && l.Bounds == nil
}

// blendPreservesZeroSrc 判断混合模式在源像素全透明时是否恒保持目标像素不变
// 入参: mode 混合模式
// 返回: bool 源透明时目标是否保持不变
func blendPreservesZeroSrc(mode BlendMode) bool {
	switch mode {
	case BlendClear, BlendSrc, BlendSrcIn, BlendDstIn, BlendSrcOut, BlendDstAtop:
		return false
	}
	return true
}

// runStrokeJobs 按并发度展开场景中全部描边任务并回填至各自独占的compiledOp与pathData槽位
// 入参: b 预算跟踪器, ops 编译命令列表, arena 冷数据仓库, jobs 待展开描边任务列表, workers 并发工作数
// 返回: error 取消错误
func runStrokeJobs(b *budget, ops []compiledOp, arena *compiledOpArena, jobs []strokeCompileJob, workers int) error {
	runOne := func(job strokeCompileJob) {
		pd := &arena.paths[ops[job.opIdx].dataIdx]
		if job.hairline {
			devPath := job.path.Transform(job.matrix)
			devStyle := job.style
			devStyle.Width = max(job.style.Width, 1)
			devStyle.Hairline = false
			devStyle.PenMatrix = Matrix{}
			devStyle.Tolerance = job.tol
			stroked, err := StrokePath(devPath, devStyle)
			if err != nil || stroked.Empty() {
				return
			}
			bounds := stroked.Bounds().Expand(1, 1)
			pd.path = stroked
			pd.bounds = bounds
			pd.matrix = Identity()
			ops[job.opIdx].pxBounds = rectToPixelBounds(bounds)
			return
		}
		if !job.style.PenMatrix.IsZero() && !job.style.PenMatrix.IsIdentity() {
			inv, ok := job.style.PenMatrix.Invert()
			if !ok {
				return
			}
			drawMat := job.matrix.Mul(job.style.PenMatrix)
			style := job.style
			style.PenMatrix = Matrix{}
			if style.Tolerance <= 0 {
				style.Tolerance = job.tol / max(drawMat.MaxScale(), 1e-6)
			}
			stroked, err := StrokePath(job.path.Transform(inv), style)
			if err != nil || stroked.Empty() {
				return
			}
			bounds := stroked.Bounds().Transform(drawMat).Expand(1, 1)
			pd.path = stroked
			pd.bounds = bounds
			pd.matrix = drawMat
			ops[job.opIdx].pxBounds = rectToPixelBounds(bounds)
			return
		}
		style := job.style
		if style.Tolerance <= 0 {
			style.Tolerance = job.tol / max(job.matrix.MaxScale(), 1e-6)
		}
		stroked, err := StrokePath(job.path, style)
		if err != nil || stroked.Empty() {
			return
		}
		bounds := stroked.Bounds().Transform(job.matrix).Expand(1, 1)
		pd.path = stroked
		pd.bounds = bounds
		ops[job.opIdx].pxBounds = rectToPixelBounds(bounds)
	}
	if workers <= 1 || len(jobs) < 4 {
		for i, job := range jobs {
			if i&31 == 0 {
				if err := b.checkContext(); err != nil {
					return err
				}
			}
			runOne(job)
		}
		return nil
	}
	if workers > len(jobs) {
		workers = len(jobs)
	}
	var nextJob atomic.Int32
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for {
				idx := int(nextJob.Add(1) - 1)
				if idx >= len(jobs) || b.checkContext() != nil {
					return
				}
				runOne(jobs[idx])
			}
		}()
	}
	wg.Wait()
	return b.checkContext()
}

// blendPreservesOpaque 判断混合模式在目标像素全不透明时是否必然保持结果全不透明
// 入参: mode 混合模式
// 返回: bool 是否保持目标不透明性
func blendPreservesOpaque(mode BlendMode) bool {
	switch mode {
	case BlendClear, BlendSrc, BlendSrcIn, BlendDstIn, BlendSrcOut, BlendDstOut, BlendDstAtop, BlendXor:
		return false
	}
	return true
}

// colorOpaqueForFormat 判断目标色彩空间编码色在指定像素格式下是否全不透明
// 入参: c 目标空间编码色, format 目标像素格式
// 返回: bool 是否全不透明
func colorOpaqueForFormat(c Color, format PixelFormat) bool {
	switch format {
	case PixelGray1, PixelGray8, PixelGray16:
		return true
	case PixelRGBA8Premul, PixelBGRA8Premul:
		return c.ToRGBA8().A == 255
	case PixelRGBA16Premul:
		return c.ToRGBA64().A == 65535
	case PixelRGBA32FPremul:
		return c.Premul().A >= 1
	case PixelAlpha8:
		return clampByte(float64(c.A)*255.0) == 255
	default:
		return false
	}
}

// opsPreserveOpaque 判断整帧命令流是否不含任何可能降低目标Alpha的操作
// 入参: ops 已编译命令列表, arena 冷数据仓库
// 返回: bool 是否保持全不透明不变性
func opsPreserveOpaque(ops []compiledOp, arena *compiledOpArena) bool {
	for i := range ops {
		cmd := &ops[i]
		switch cmd.op {
		case opFill, opDrawImage, opDrawMask, opDrawGlyphRun:
			if !blendPreservesOpaque(cmd.blend) {
				return false
			}
		case opPushLayer:
			l := &arena.layers[cmd.dataIdx].layer
			if !blendPreservesOpaque(l.Blend) || l.Filter != nil || l.BackdropFilter != nil || l.Knockout {
				return false
			}
		}
	}
	return true
}

// opCoversTileOpaque 判断单条根层命令是否无裁剪、BlendNormal且全不透明地严格覆盖目标瓦片
// 入参: cmd 顶层命令, arena 冷数据仓库, tileRect 瓦片像素矩形, format 目标像素格式, space 目标色彩空间, hdrPeakNits HDR峰值亮度
// 返回: bool 是否严格覆盖整瓦片
func opCoversTileOpaque(cmd *compiledOp, arena *compiledOpArena, tileRect image.Rectangle, format PixelFormat, space ColorSpace, hdrPeakNits float64) bool {
	if cmd.blend != BlendNormal {
		return false
	}
	if cmd.op == opFill {
		if cmd.flags&opFlagIsRect == 0 || cmd.paintIdx >= 0 {
			return false
		}
		col := cmd.solidColor
		if hdrPeakNits > 0 {
			col = ToneMapHDR(col, hdrPeakNits)
		}
		if !colorOpaqueForFormat(encodeColorForSpace(col, space), format) {
			return false
		}
		r := arena.paths[cmd.dataIdx].solidRect
		return r.Min.X <= float64(tileRect.Min.X) && r.Min.Y <= float64(tileRect.Min.Y) && r.Max.X >= float64(tileRect.Max.X) && r.Max.Y >= float64(tileRect.Max.Y)
	}
	if cmd.op == opDrawImage {
		img := &arena.images[cmd.dataIdx]
		if img.surface == nil || !img.surface.Opaque || img.opacity < 1 || img.filter == FilterBicubic || img.imgPlan == nil {
			return false
		}
		return img.imgPlan.coversTile(tileRect)
	}
	return false
}

// opsHasFullOpaqueCover 判断顶层命令流是否存在严格覆盖整视口的不透明遮挡命令
// 入参: ops 命令列表, arena 冷数据仓库, region 渲染视口, format 目标像素格式, space 目标色彩空间, hdrPeakNits HDR峰值亮度
// 返回: bool 是否存在全视口不透明覆盖
func opsHasFullOpaqueCover(ops []compiledOp, arena *compiledOpArena, region image.Rectangle, format PixelFormat, space ColorSpace, hdrPeakNits float64) bool {
	for i := 0; i < len(ops); i++ {
		if ops[i].op == opPushLayer {
			if int(ops[i].pairIdx) > i {
				i = int(ops[i].pairIdx)
			} else {
				break
			}
			continue
		}
		if opCoversTileOpaque(&ops[i], arena, region, format, space, hdrPeakNits) {
			return true
		}
	}
	return false
}

// binTileOps 复用帧级池化缓冲将顶层图元与顶层图层子树按像素包围盒保序分桶，并追踪瓦片级不透明遮挡剔除起点
// 入参: frame 已编译帧对象, region 渲染视口矩形, format 目标像素格式, space 目标色彩空间, hdrPeakNits HDR峰值亮度
func binTileOps(frame *preparedRenderFrame, region image.Rectangle, format PixelFormat, space ColorSpace, hdrPeakNits float64) {
	ops := frame.ops
	arena := &frame.arena
	cols, rows := frame.cols, frame.rows
	totalTiles := cols * rows
	coverStart := frame.coverStart
	if cap(coverStart) < totalTiles {
		coverStart = make([]int, totalTiles)
	} else {
		coverStart = coverStart[:totalTiles]
	}
	for i := range coverStart {
		coverStart[i] = -1
	}
	frame.coverStart = coverStart
	items := frame.binItems[:0]
	for i := 0; i < len(ops); i++ {
		start := i
		end := i + 1
		box := ops[i].pxBounds
		opaqueCand := false
		if ops[i].op == opPushLayer {
			if int(ops[i].pairIdx) > i {
				end = int(ops[i].pairIdx) + 1
				i = int(ops[i].pairIdx)
			} else {
				end = len(ops)
				i = len(ops) - 1
			}
		} else if ops[i].op == opPopLayer {
			continue
		} else if ops[i].blend == BlendNormal {
			if ops[i].op == opFill && ops[i].flags&opFlagIsRect != 0 && ops[i].paintIdx < 0 {
				col := ops[i].solidColor
				if hdrPeakNits > 0 {
					col = ToneMapHDR(col, hdrPeakNits)
				}
				opaqueCand = colorOpaqueForFormat(encodeColorForSpace(col, space), format)
			} else if ops[i].op == opDrawImage {
				img := &arena.images[ops[i].dataIdx]
				if img.surface != nil && img.surface.Opaque && img.opacity == 1 && img.filter != FilterBicubic && img.imgPlan != nil {
					opaqueCand = true
				}
			}
		}
		clipped := box.Intersect(region)
		if clipped.Empty() {
			continue
		}
		tx0 := (clipped.Min.X - region.Min.X) / tileSize
		ty0 := (clipped.Min.Y - region.Min.Y) / tileSize
		tx1 := (clipped.Max.X - 1 - region.Min.X) / tileSize
		ty1 := (clipped.Max.Y - 1 - region.Min.Y) / tileSize
		items = append(items, binTopItem{
			start: start,
			end:   end,
			tx0:   tx0,
			ty0:   ty0,
			tx1:   tx1,
			ty1:   ty1,
		})
		if opaqueCand {
			cmd := &ops[start]
			for ty := ty0; ty <= ty1; ty++ {
				rowOff := ty * cols
				for tx := tx0; tx <= tx1; tx++ {
					ti := rowOff + tx
					tileRect := makeTileRect(region, tx, ty)
					if cmd.op == opFill {
						r := arena.paths[cmd.dataIdx].solidRect
						if r.Min.X <= float64(tileRect.Min.X) && r.Min.Y <= float64(tileRect.Min.Y) && r.Max.X >= float64(tileRect.Max.X) && r.Max.Y >= float64(tileRect.Max.Y) {
							coverStart[ti] = start
						}
					} else if arena.images[cmd.dataIdx].imgPlan.coversTile(tileRect) {
						coverStart[ti] = start
					}
				}
			}
		}
	}
	frame.binItems = items
	counts := frame.binCounts
	if cap(counts) < totalTiles {
		counts = make([]int, totalTiles)
	} else {
		counts = counts[:totalTiles]
		clear(counts)
	}
	frame.binCounts = counts
	totalEntries := 0
	for _, it := range items {
		for ty := it.ty0; ty <= it.ty1; ty++ {
			rowOff := ty * cols
			for tx := it.tx0; tx <= it.tx1; tx++ {
				ti := rowOff + tx
				if it.end <= coverStart[ti] {
					continue
				}
				counts[ti]++
				totalEntries++
			}
		}
	}
	bins := frame.bins
	if cap(bins) < totalTiles {
		bins = make([][]tileOpSpan, totalTiles)
	} else {
		bins = bins[:totalTiles]
		clear(bins)
	}
	frame.bins = bins
	if totalEntries == 0 {
		return
	}
	flat := frame.flatBins
	if cap(flat) < totalEntries {
		flat = make([]tileOpSpan, 0, totalEntries)
	} else {
		flat = flat[:0]
	}
	frame.flatBins = flat
	pos := 0
	for i, c := range counts {
		if c > 0 {
			bins[i] = flat[pos : pos : pos+c]
			pos += c
		}
	}
	for _, it := range items {
		for ty := it.ty0; ty <= it.ty1; ty++ {
			rowOff := ty * cols
			for tx := it.tx0; tx <= it.tx1; tx++ {
				ti := rowOff + tx
				if it.end <= coverStart[ti] {
					continue
				}
				bin := bins[ti]
				if n := len(bin); n > 0 && bin[n-1].end == it.start {
					bin[n-1].end = it.end
				} else {
					bins[ti] = append(bin, tileOpSpan{start: it.start, end: it.end})
				}
			}
		}
	}
}

// exceedsPixelLimit 无溢出判断给定宽高像素总数是否超过上限
// 入参: w 宽度, h 高度, maxPixels 最大像素上限
// 返回: bool 是否超限
func exceedsPixelLimit(w, h int, maxPixels int64) bool {
	return maxPixels > 0 && w > 0 && h > 0 && int64(w) > maxPixels/int64(h)
}

// checkedRGBA8Bytes 无溢出计算指定宽高RGBA8图像的64位总字节数
// 入参: w 宽度, h 高度
// 返回: int64 总字节数, bool 是否未溢出int64
func checkedRGBA8Bytes(w, h int) (int64, bool) {
	if w <= 0 || h <= 0 || int64(w) > math.MaxInt64/4 {
		return 0, false
	}
	rowBytes := int64(w) * 4
	if int64(h) > math.MaxInt64/rowBytes {
		return 0, false
	}
	return rowBytes * int64(h), true
}

// checkedSurfaceMemBytes 无溢出计算指定像素表面的总字节数并校验不超过当前平台安全分配上限
// 入参: w 宽度, h 高度, format 像素格式
// 返回: int64 总字节数, bool 是否合法可分配
func checkedSurfaceMemBytes(w, h int, format PixelFormat) (int64, bool) {
	if w <= 0 || h <= 0 {
		return 0, false
	}
	var rowBytes int64
	if format == PixelGray1 {
		rowBytes = (int64(w)-1)/8 + 1
	} else {
		bpp := int64(format.BytesPerPixel())
		if int64(w) > math.MaxInt64/bpp {
			return 0, false
		}
		rowBytes = int64(w) * bpp
	}
	if int64(h) > math.MaxInt64/rowBytes {
		return 0, false
	}
	total := rowBytes * int64(h)
	if uint64(total) > surfaceMaxAllocBytes {
		return 0, false
	}
	return total, true
}

// alignBandHeight 无溢出将条带高度向上对齐至tileSize倍数并钳位至输出高度
// 入参: bandH 期望条带高度, outH 输出总高度
// 返回: int 对齐后的安全条带高度
func alignBandHeight(bandH, outH int) int {
	if bandH >= outH {
		return outH
	}
	rem := bandH % tileSize
	if rem == 0 {
		return bandH
	}
	add := tileSize - rem
	if bandH > outH-add {
		return outH
	}
	return bandH + add
}

// prepareRenderTarget 统一校验流式条带与编码渲染的参数、Context、裁剪视口、像素限额及单行可寻址上限
// 入参: ctx 取消Context, width 输出宽度, height 输出高度, opts 渲染选项, allowEmpty 裁剪为空时是否返回nil
// 返回: *budget 预算跟踪器, image.Rectangle 有效渲染视口, error 参数、取消或限额错误
func prepareRenderTarget(ctx context.Context, width, height int, opts RenderOptions, allowEmpty bool) (*budget, image.Rectangle, error) {
	if width <= 0 || height <= 0 {
		return nil, image.Rectangle{}, ErrInvalid
	}
	b := newBudget(ctx, opts.Limits)
	if err := b.checkContext(); err != nil {
		return nil, image.Rectangle{}, err
	}
	region := image.Rect(0, 0, width, height)
	if opts.Region != nil {
		region = region.Intersect(*opts.Region)
	}
	if region.Empty() {
		if allowEmpty {
			return b, region, nil
		}
		return nil, image.Rectangle{}, ErrInvalid
	}
	if exceedsPixelLimit(region.Dx(), region.Dy(), b.limits.MaxPixels) {
		return nil, image.Rectangle{}, ErrLimit
	}
	if _, ok := surfaceRowBytes(region.Dx(), PixelRGBA8Premul); !ok {
		return nil, image.Rectangle{}, ErrLimit
	}
	return b, region, nil
}

// filterTempMemBytes 精确估算图层滤镜输出表面与执行期工作缓冲字节数并防止整型溢出
// 入参: f 滤镜实例, w 宽度, h 高度, format 像素格式
// 返回: int64 滤镜输出表面字节数, int64 执行期临时缓冲字节数, bool 是否未溢出可分配
func filterTempMemBytes(f Filter, w, h int, format PixelFormat) (int64, int64, bool) {
	outBytes, ok := checkedSurfaceMemBytes(w, h, format)
	if !ok {
		return 0, 0, false
	}
	var scratch int64
	addScratch := func(v int64) bool {
		if v < 0 || scratch > math.MaxInt64-v {
			return false
		}
		scratch += v
		return true
	}
	pixCount := int64(w) * int64(h)
	rgbaBytes, rgbaOK := checkedRGBA8Bytes(w, h)
	countBlurPasses := func(radius float64) int {
		passes, _ := blurBoxPasses(radius)
		active := 0
		for _, p := range passes {
			if p.left > 0 || p.right > 0 {
				active++
			}
		}
		return active
	}
	addRGBAWork := func() bool {
		if !rgbaOK {
			return false
		}
		return format == PixelRGBA8Premul || (addScratch(rgbaBytes) && addScratch(rgbaBytes))
	}
	addAlphaBlur := func(radius float64) bool {
		if !addRGBAWork() || !addScratch(pixCount) {
			return false
		}
		return countBlurPasses(radius) == 0 || addScratch(pixCount)
	}
	switch flt := f.(type) {
	case BlurFilter:
		if !addRGBAWork() {
			return 0, 0, false
		}
		active := countBlurPasses(flt.Radius)
		if active == 1 && !addScratch(rgbaBytes) {
			return 0, 0, false
		}
		if active > 1 && (!addScratch(rgbaBytes) || !addScratch(rgbaBytes)) {
			return 0, 0, false
		}
	case *BlurFilter:
		if flt != nil {
			return filterTempMemBytes(*flt, w, h, format)
		}
	case DropShadowFilter:
		if !addAlphaBlur(flt.Radius) {
			return 0, 0, false
		}
	case *DropShadowFilter:
		if flt != nil && !addAlphaBlur(flt.Radius) {
			return 0, 0, false
		}
	case InnerShadowFilter:
		if !addAlphaBlur(flt.Radius) {
			return 0, 0, false
		}
	case *InnerShadowFilter:
		if flt != nil && !addAlphaBlur(flt.Radius) {
			return 0, 0, false
		}
	case GlowFilter:
		if !addAlphaBlur(flt.Radius) {
			return 0, 0, false
		}
	case *GlowFilter:
		if flt != nil && !addAlphaBlur(flt.Radius) {
			return 0, 0, false
		}
	case SoftEdgeFilter:
		if !addRGBAWork() {
			return 0, 0, false
		}
		if flt.Radius > 0 && !math.IsInf(flt.Radius, 0) {
			if pixCount > math.MaxInt64/8 || !addScratch(pixCount*8) {
				return 0, 0, false
			}
		}
	case *SoftEdgeFilter:
		if flt != nil {
			return filterTempMemBytes(*flt, w, h, format)
		}
	}
	return outBytes, scratch, true
}

// estimateGlobalFilterMinExtraBytes 估算全局滤镜路径中顶层无裁剪滤镜图层必然消耗的最小临时内存下界，用于分配整幅画布前提前拦截预算超限
// 入参: frame 已编译帧数据, region 渲染视口, format 目标表面格式
// 返回: int64 最小额外临时内存字节数, bool 是否未溢出可分配
func estimateGlobalFilterMinExtraBytes(frame *preparedRenderFrame, region image.Rectangle, format PixelFormat) (int64, bool) {
	depth := 0
	var maxExtra int64
	for i := range frame.ops {
		cmd := &frame.ops[i]
		switch cmd.op {
		case opPushLayer:
			if depth == 0 {
				ld := &frame.arena.layers[cmd.dataIdx]
				if ld.layer.Clip.Empty() && (ld.layer.Filter != nil || ld.layer.BackdropFilter != nil) {
					offRect := region
					if ld.layer.BackdropFilter == nil && !isPointFilter(ld.layer.Filter) {
						if fm, ok := filterLocalMargin(ld.layer.Filter); ok && ld.layer.Blend == BlendNormal && isZeroPreservingLocalFilter(ld.layer.Filter) {
							drawBounds := ld.contentPxBounds.Intersect(region)
							compactOff := expandPixelRect(drawBounds, fm).Intersect(region)
							offRect = compactOff
						}
					}
					if !offRect.Empty() {
						ow, oh := offRect.Dx(), offRect.Dy()
						var offMem int64
						if format != PixelRGBA8Premul || int64(ow) > int64(tileSize*tileSize)/int64(oh) {
							var ok bool
							offMem, ok = checkedSurfaceMemBytes(ow, oh, format)
							if !ok {
								return 0, false
							}
						}
						var fOut, fScratch int64
						if ld.layer.Filter != nil {
							var ok bool
							fOut, fScratch, ok = filterTempMemBytes(ld.layer.Filter, ow, oh, format)
							if !ok {
								return 0, false
							}
						}
						var bdMem int64
						if ld.layer.BackdropFilter != nil {
							bdSurf, ok := checkedSurfaceMemBytes(ow, oh, format)
							if !ok {
								return 0, false
							}
							bdOut, bdScratch, ok := filterTempMemBytes(ld.layer.BackdropFilter, ow, oh, format)
							if !ok || bdSurf > math.MaxInt64-bdOut || bdSurf+bdOut > math.MaxInt64-bdScratch {
								return 0, false
							}
							bdMem = bdSurf + bdOut + bdScratch
						}
						peakScratch := max(fScratch, bdMem)
						if offMem > math.MaxInt64-fOut || offMem+fOut > math.MaxInt64-peakScratch {
							return 0, false
						}
						layerExtra := offMem + fOut + peakScratch
						if layerExtra > maxExtra {
							maxExtra = layerExtra
						}
					}
				}
			}
			depth++
		case opPopLayer:
			if depth > 0 {
				depth--
			}
		}
	}
	return maxExtra, true
}

// defaultBandHeight 计算对齐tileSize且单条带严格不超过2MiB池化档位的默认流式条带高度
// 入参: width 视口宽度, height 视口高度, pngWorkers 编码并行度
// 返回: int 默认条带高度
func defaultBandHeight(width, height, pngWorkers int) int {
	const targetBandBytes = int64(surfacePoolMaxHotItemBytes)
	rowBytes := max(int64(width)*4, int64(1))
	maxBandH := max(tileSize, int((targetBandBytes/rowBytes)/int64(tileSize))*tileSize)
	bandH := min(tileSize*2, maxBandH)
	if pngWorkers > 1 {
		ideal := max(tileSize*2, alignBandHeight((height-1)/pngWorkers+1, height))
		bandH = min(ideal, maxBandH)
	}
	if bandH > height {
		bandH = height
	}
	return max(bandH, 1)
}

// makeTileRect 计算指定瓦片行列对应的裁剪后像素矩形
// 入参: region 总渲染区域, tx 列号, ty 行号
// 返回: image.Rectangle 瓦片像素矩形
func makeTileRect(region image.Rectangle, tx, ty int) image.Rectangle {
	x0 := region.Min.X + tx*tileSize
	y0 := region.Min.Y + ty*tileSize
	x1 := min(x0+tileSize, region.Max.X)
	y1 := min(y0+tileSize, region.Max.Y)
	return image.Rect(x0, y0, x1, y1)
}

// runColdGlyphJobs 多核并发光栅化帧内去重后的冷字形，并由主Goroutine按确定顺序回填、紧缩零覆盖字形与重建瓦片范围索引
// 入参: b 预算跟踪器, ops 编译命令列表, arena 冷数据仓库, cache 字形缓存, jobs 冷字形任务列表, refs 占位槽位映射, batches 待回填字形批次, workers 并发数
// 返回: error 取消错误
func runColdGlyphJobs(b *budget, ops []compiledOp, arena *compiledOpArena, cache *GlyphCache, jobs []coldGlyphJob, refs []coldGlyphRef, batches []pendingGlyphBatch, workers int) error {
	n := len(jobs)
	if workers <= 1 || n < 4 {
		for i := range n {
			if i&15 == 0 {
				if err := b.checkContext(); err != nil {
					return err
				}
			}
			j := &jobs[i]
			j.bm = rasterizeAndPutGlyph(cache, j.key, j.path, j.subMat, j.pb, j.rule, j.tol)
		}
	} else {
		gw := min(workers, n)
		var next atomic.Int32
		var wg sync.WaitGroup
		wg.Add(gw)
		for range gw {
			go func() {
				defer wg.Done()
				for {
					k := int(next.Add(1) - 1)
					if k >= n || b.checkContext() != nil {
						return
					}
					j := &jobs[k]
					j.bm = rasterizeAndPutGlyph(cache, j.key, j.path, j.subMat, j.pb, j.rule, j.tol)
				}
			}()
		}
		wg.Wait()
		if err := b.checkContext(); err != nil {
			return err
		}
	}
	for _, ref := range refs {
		arena.glyphPool[ref.poolIdx].bm = jobs[ref.jobIdx].bm
	}
	for _, pb := range batches {
		gd := &arena.glyphs[pb.gIdx]
		cmd := &ops[pb.opIdx]
		start := int(gd.glyphStart)
		end := int(gd.glyphEnd)
		w := start
		minX, minY := math.MaxInt, math.MaxInt
		maxX, maxY := math.MinInt, math.MinInt
		for i := start; i < end; i++ {
			g := arena.glyphPool[i]
			bm := g.bm
			if bm == nil || bm.width <= 0 || bm.height <= 0 {
				continue
			}
			bx0 := g.gx + bm.offsetX
			by0 := g.gy + bm.offsetY
			bx1 := bx0 + bm.width
			by1 := by0 + bm.height
			if bx0 < minX {
				minX = bx0
			}
			if by0 < minY {
				minY = by0
			}
			if bx1 > maxX {
				maxX = bx1
			}
			if by1 > maxY {
				maxY = by1
			}
			arena.glyphPool[w] = g
			w++
		}
		for i := w; i < end; i++ {
			arena.glyphPool[i].bm = nil
		}
		gd.glyphEnd = int32(w)
		if w == start {
			gd.bounds = Rect{}
			gd.tileIdx = -1
			cmd.pxBounds = image.Rectangle{}
			continue
		}
		gd.bounds = Rect{Min: Point{X: float64(minX), Y: float64(minY)}, Max: Point{X: float64(maxX), Y: float64(maxY)}}
		gd.tileIdx = buildGlyphTileIndexArena(arena, arena.glyphPool[start:w], minX, minY, maxX, maxY)
		cmd.pxBounds = image.Rect(minX, minY, maxX, maxY)
	}
	return nil
}

// addCompiledPaint 编译单个着色器：纯色直接返回内联颜色与paintIdx=-1，非纯色写入arena.paints并复用帧内底纹与渐变LUT缓存
// 入参: st 帧级场景编译上下文, paint 源着色器, m 设备矩阵
// 返回: Color 内联纯色, int32 着色器索引(-1表示纯色), uint8 标志位, error 预算或底纹错误
func addCompiledPaint(st *sceneCompileState, paint Paint, m Matrix) (Color, int32, uint8, error) {
	if paint.Kind == PaintSolid {
		return paint.Color, -1, 0, nil
	}
	patSurf, patTile, err := compilePatternSurface(st.b, st.arena, paint, m, &st.patCache)
	if err != nil {
		return Color{}, -1, 0, err
	}
	paintInv, hasPaintInv := preparePaintMatrix(paint, m)
	if collapsed, ok := collapseSubpixelPattern(paint, patSurf, patTile, paintInv, hasPaintInv); ok {
		return collapsed.Color, -1, 0, nil
	}
	gradLUT, gradBgPx, gradHasBg, gradOpaque := compileGradientLUT(st, paint)
	var flags uint8
	if hasPaintInv {
		flags |= opFlagHasPaintInv
	}
	if gradHasBg {
		flags |= opFlagGradHasBg
	}
	if gradOpaque {
		flags |= opFlagGradOpaque
	}
	mesh, err := compileMeshBVH(st.b, paint, m, st.tol)
	if err != nil {
		return Color{}, -1, 0, err
	}
	pIdx := int32(len(st.arena.paints))
	st.arena.paints = append(st.arena.paints, compiledPaintData{
		paint:       paint,
		paintInv:    paintInv,
		mesh:        mesh,
		gradLUT:     gradLUT,
		gradBgPx:    gradBgPx,
		patternSurf: patSurf,
		patternTile: patTile,
	})
	return Color{}, pIdx, flags, nil
}

// compileSceneOps 递归展平嵌套Scene并填充64字节紧凑热头与SoA冷数据仓库，同时校验图层深度限额并收集描边与冷字形并发任务
// 入参: st 帧级场景编译上下文, s 源场景, parentMat 累积矩阵, depth 子场景嵌套深度, layerDepth 图层嵌套深度
// 返回: error 预算或取消错误
func compileSceneOps(st *sceneCompileState, s *Scene, parentMat Matrix, depth, layerDepth int) error {
	b := st.b
	if b.limits.MaxLayers > 0 && (depth > b.limits.MaxLayers || layerDepth > b.limits.MaxLayers) {
		return ErrLimit
	}
	arena := st.arena
	for i, op := range s.ops {
		if i&63 == 0 {
			if err := b.checkContext(); err != nil {
				return err
			}
		}
		idx := s.opIndex[i]
		switch op {
		case opFill:
			c := s.fills[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			p := s.paths[c.pathIdx]
			solidCol, paintIdx, flags, err := addCompiledPaint(st, s.paints[c.paintIdx], m)
			if err != nil {
				return err
			}
			bounds := p.Bounds().Transform(m).Expand(1, 1)
			solidRect, isRect := pathRectTransformed(p, m)
			if isRect {
				flags |= opFlagIsRect
			}
			pathIdx := int32(len(arena.paths))
			arena.paths = append(arena.paths, compiledPathData{
				path:      p,
				matrix:    m,
				bounds:    bounds,
				solidRect: solidRect,
			})
			st.out = append(st.out, compiledOp{
				pxBounds:   rectToPixelBounds(bounds),
				solidColor: solidCol,
				dataIdx:    pathIdx,
				paintIdx:   paintIdx,
				op:         opFill,
				rule:       c.rule,
				flags:      flags,
			})
		case opStroke:
			c := s.strokeOps[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			style := s.strokes[c.strokeIdx]
			srcPath := s.paths[c.pathIdx]
			solidCol, paintIdx, flags, err := addCompiledPaint(st, s.paints[c.paintIdx], m)
			if err != nil {
				return err
			}
			pathIdx := int32(len(arena.paths))
			arena.paths = append(arena.paths, compiledPathData{matrix: m})
			opIdx := len(st.out)
			st.out = append(st.out, compiledOp{
				solidColor: solidCol,
				dataIdx:    pathIdx,
				paintIdx:   paintIdx,
				op:         opFill,
				rule:       FillNonZero,
				flags:      flags,
			})
			st.strokeJobs = append(st.strokeJobs, strokeCompileJob{
				opIdx:    opIdx,
				path:     srcPath,
				style:    style,
				matrix:   m,
				tol:      st.tol,
				hairline: style.Hairline,
			})
		case opDrawImage:
			c := s.images[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			inv, hasInv := m.Invert()
			bounds := c.dst.Transform(m).Expand(1, 1)
			var flags uint8
			if hasInv {
				flags |= opFlagHasInv
			}
			imgIdx := int32(len(arena.images))
			arena.images = append(arena.images, compiledImageData{
				surface:   s.surfaces[c.surfIdx],
				dstRect:   c.dst,
				bounds:    bounds,
				matrix:    m,
				invMatrix: inv,
				filter:    c.filter,
				opacity:   c.opacity,
			})
			st.out = append(st.out, compiledOp{
				pxBounds: rectToPixelBounds(bounds),
				dataIdx:  imgIdx,
				paintIdx: -1,
				op:       opDrawImage,
				flags:    flags,
			})
		case opDrawMask:
			c := s.images[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			solidCol, paintIdx, flags, err := addCompiledPaint(st, s.paints[c.paintIdx], m)
			if err != nil {
				return err
			}
			inv, hasInv := m.Invert()
			if hasInv {
				flags |= opFlagHasInv
			}
			bounds := c.dst.Transform(m).Expand(1, 1)
			imgIdx := int32(len(arena.images))
			arena.images = append(arena.images, compiledImageData{
				surface:   s.surfaces[c.surfIdx],
				dstRect:   c.dst,
				bounds:    bounds,
				matrix:    m,
				invMatrix: inv,
				filter:    c.filter,
			})
			st.out = append(st.out, compiledOp{
				pxBounds:   rectToPixelBounds(bounds),
				solidColor: solidCol,
				dataIdx:    imgIdx,
				paintIdx:   paintIdx,
				op:         opDrawMask,
				flags:      flags,
			})
		case opDrawGlyphRun:
			c := s.glyphCmds[idx]
			run := &s.glyphRuns[c.runIdx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			paint := s.paints[c.paintIdx]
			if err := compileGlyphRunOp(st, run, m, paint); err != nil {
				return err
			}
		case opDrawScene:
			c := s.subCmds[idx]
			sub := s.subScenes[c.sceneIdx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			if c.opacity < 1 {
				if b.limits.MaxLayers > 0 && layerDepth+1 > b.limits.MaxLayers {
					return ErrLimit
				}
				lIdx := int32(len(arena.layers))
				arena.layers = append(arena.layers, compiledLayerData{
					layer:  LayerSpec{Opacity: arena.allocOpacity(c.opacity), Isolated: true},
					matrix: m,
				})
				st.out = append(st.out, compiledOp{op: opPushLayer, dataIdx: lIdx, paintIdx: -1})
				if err := compileSceneOps(st, sub, m, depth+1, layerDepth+1); err != nil {
					return err
				}
				st.out = append(st.out, compiledOp{op: opPopLayer, paintIdx: -1})
			} else {
				if err := compileSceneOps(st, sub, m, depth+1, layerDepth); err != nil {
					return err
				}
			}
		case opPushLayer:
			layerDepth++
			if b.limits.MaxLayers > 0 && layerDepth > b.limits.MaxLayers {
				return ErrLimit
			}
			c := s.layerCmds[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			spec := s.layers[c.layerIdx]
			ld := compiledLayerData{
				layer:   spec,
				matrix:  m,
				maskLUT: compileSoftMaskLUT(spec.Mask),
			}
			if spec.Bounds != nil {
				ld.layerBounds = rectToPixelBounds(spec.Bounds.Transform(m))
			}
			if !spec.Clip.Empty() {
				ld.clipBounds = rectToPixelBounds(spec.Clip.Bounds().Transform(m))
				ld.clipAxisRect, ld.hasClipAxis = pathAxisAlignedPixelRect(spec.Clip, m)
				if !ld.hasClipAxis {
					if fr, ok := pathRectTransformed(spec.Clip, m); ok {
						ld.clipFloatRect = fr
						ld.clipInnerRect = floatRectInnerPixels(fr)
						ld.hasClipFloat = true
					}
				}
			}
			lIdx := int32(len(arena.layers))
			arena.layers = append(arena.layers, ld)
			st.out = append(st.out, compiledOp{op: opPushLayer, dataIdx: lIdx, paintIdx: -1})
		case opPopLayer:
			if layerDepth > 0 {
				layerDepth--
			}
			st.out = append(st.out, compiledOp{op: opPopLayer, paintIdx: -1})
		}
	}
	return nil
}

// glyphL1RunSlot 计算同字体字形序列内指定gid与subXY在512槽无锁直映L1缓存中的槽位索引
// 入参: baseHash 同run预计算的字体与矩阵哈希基值, gid 字形编号, subXY 打包1/4子像素相位
// 返回: int 槽位索引[0..511]
func glyphL1RunSlot(baseHash uint64, gid uint32, subXY uint8) int {
	h := baseHash ^ ((uint64(gid)<<4 | uint64(subXY)) * 0x9E3779B97F4A7C15)
	h ^= h >> 17
	return int(h & (glyphL1Slots - 1))
}

// buildGlyphTileIndexArena 在扁平Arena中为跨多瓦片的水平或垂直字形序列构建按tileSize分桶的[start,end)切片范围索引
// 入参: arena 冷数据仓库, glyphs 已编译字形子切片, minX 包围盒最小X, minY 最小Y, maxX 最大X, maxY 最大Y
// 返回: int32 瓦片范围索引在arena.glyphTileIdx中的下标（收益不足或单瓦片时返回-1）
func buildGlyphTileIndexArena(arena *compiledOpArena, glyphs []compiledGlyph, minX, minY, maxX, maxY int) int32 {
	n := len(glyphs)
	if n < 16 || maxX <= minX || maxY <= minY {
		return -1
	}
	bxMin, bxMax := minX>>7, (maxX-1)>>7
	byMin, byMax := minY>>7, (maxY-1)>>7
	dx := bxMax - bxMin + 1
	dy := byMax - byMin + 1
	if dx <= 1 && dy <= 1 {
		return -1
	}
	vertical := dy > dx
	minB, buckets := bxMin, dx
	if vertical {
		minB, buckets = byMin, dy
	}
	if buckets <= 1 || buckets > 4096 {
		return -1
	}
	baseOff := len(arena.glyphTileStart)
	need := baseOff + buckets
	if cap(arena.glyphTileStart) < need {
		ns := make([]int32, need, max(need, cap(arena.glyphTileStart)*2))
		copy(ns, arena.glyphTileStart)
		arena.glyphTileStart = ns
	} else {
		arena.glyphTileStart = arena.glyphTileStart[:need]
	}
	if cap(arena.glyphTileEnd) < need {
		ne := make([]int32, need, max(need, cap(arena.glyphTileEnd)*2))
		copy(ne, arena.glyphTileEnd)
		arena.glyphTileEnd = ne
	} else {
		arena.glyphTileEnd = arena.glyphTileEnd[:need]
	}
	start := arena.glyphTileStart[baseOff:need]
	end := arena.glyphTileEnd[baseOff:need]
	for i := range start {
		start[i] = int32(n)
		end[i] = 0
	}
	for i, g := range glyphs {
		bm := g.bm
		var b0, b1 int
		if vertical {
			y0 := g.gy + bm.offsetY
			b0 = (y0 >> 7) - minB
			b1 = ((y0 + bm.height - 1) >> 7) - minB
		} else {
			x0 := g.gx + bm.offsetX
			b0 = (x0 >> 7) - minB
			b1 = ((x0 + bm.width - 1) >> 7) - minB
		}
		if b0 < 0 {
			b0 = 0
		}
		if b1 >= buckets {
			b1 = buckets - 1
		}
		ii := int32(i)
		ie := ii + 1
		for b := b0; b <= b1; b++ {
			if ii < start[b] {
				start[b] = ii
			}
			if ie > end[b] {
				end[b] = ie
			}
		}
	}
	var totalSpan int64
	for b := range buckets {
		if end[b] > start[b] {
			totalSpan += int64(end[b] - start[b])
		}
	}
	if totalSpan*4 > int64(n)*int64(buckets)*3 {
		arena.glyphTileStart = arena.glyphTileStart[:baseOff]
		arena.glyphTileEnd = arena.glyphTileEnd[:baseOff]
		return -1
	}
	idx := int32(len(arena.glyphTileIdx))
	arena.glyphTileIdx = append(arena.glyphTileIdx, glyphTileIndex{
		minBucket: int32(minB),
		off:       int32(baseOff),
		count:     int32(buckets),
		vertical:  vertical,
	})
	return idx
}

// compileGlyphRunOp 将定位字形序列编译为扁平Arena中的子像素Alpha8位图贴图指令，多核模式下将冷字形去重并纳入两阶段并发光栅化队列
// 入参: st 帧级场景编译上下文, run 字形序列指针, m 设备矩阵, paint 着色器
// 返回: error 预算或底纹编译错误
func compileGlyphRunOp(st *sceneCompileState, run *GlyphRun, m Matrix, paint Paint) error {
	if run == nil || len(run.Glyphs) == 0 {
		return nil
	}
	b := st.b
	tol := st.tol
	cache := st.glyphCache
	ws := st.ws
	arena := st.arena
	canCache := st.fastGrad && paint.Kind == PaintSolid && run.FontID != 0 && cache != nil && m.IsAffine() && run.FontMatrix.IsAffine()
	var qm00, qm01, qm10, qm11 int32
	var linMat Matrix
	if canCache {
		linMat = m.Mul(run.FontMatrix)
		var qok bool
		qm00, qm01, qm10, qm11, qok = quantizeGlyphLinear2x2(linMat)
		if !qok {
			canCache = false
		}
	}
	if !canCache {
		return expandGlyphRunToFills(st, run, m, paint)
	}
	batchStart := len(arena.glyphPool)
	minX, minY := math.MaxInt, math.MaxInt
	maxX, maxY := math.MinInt, math.MinInt
	hasPending := false
	flushBatch := func() {
		batchEnd := len(arena.glyphPool)
		if batchEnd == batchStart {
			return
		}
		gIdx := int32(len(arena.glyphs))
		if hasPending {
			arena.glyphs = append(arena.glyphs, compiledGlyphData{
				glyphStart: int32(batchStart),
				glyphEnd:   int32(batchEnd),
				tileIdx:    -1,
			})
			opIdx := len(st.out)
			st.out = append(st.out, compiledOp{
				solidColor: paint.Color,
				dataIdx:    gIdx,
				paintIdx:   -1,
				op:         opDrawGlyphRun,
			})
			st.coldBatches = append(st.coldBatches, pendingGlyphBatch{opIdx: opIdx, gIdx: gIdx})
			hasPending = false
		} else {
			pb := image.Rect(minX, minY, maxX, maxY)
			ti := buildGlyphTileIndexArena(arena, arena.glyphPool[batchStart:batchEnd], minX, minY, maxX, maxY)
			arena.glyphs = append(arena.glyphs, compiledGlyphData{
				bounds:     Rect{Min: Point{X: float64(minX), Y: float64(minY)}, Max: Point{X: float64(maxX), Y: float64(maxY)}},
				glyphStart: int32(batchStart),
				glyphEnd:   int32(batchEnd),
				tileIdx:    ti,
			})
			st.out = append(st.out, compiledOp{
				pxBounds:   pb,
				solidColor: paint.Color,
				dataIdx:    gIdx,
				paintIdx:   -1,
				op:         opDrawGlyphRun,
			})
		}
		batchStart = batchEnd
		minX, minY = math.MaxInt, math.MaxInt
		maxX, maxY = math.MinInt, math.MinInt
	}
	emitFallbackFill := func(g GlyphItem, p Path) {
		if p.Empty() {
			return
		}
		gm := m.Mul(Translate(g.X, g.Y)).Mul(run.FontMatrix)
		bounds := p.Bounds().Transform(gm).Expand(1, 1)
		solidRect, isRect := pathRectTransformed(p, gm)
		var flags uint8
		if isRect {
			flags |= opFlagIsRect
		}
		pIdx := int32(len(arena.paths))
		arena.paths = append(arena.paths, compiledPathData{
			path:      p,
			matrix:    gm,
			bounds:    bounds,
			solidRect: solidRect,
		})
		st.out = append(st.out, compiledOp{
			pxBounds:   rectToPixelBounds(bounds),
			solidColor: paint.Color,
			dataIdx:    pIdx,
			paintIdx:   -1,
			op:         opFill,
			rule:       run.Rule,
			flags:      flags,
		})
	}
	f2, f5 := run.FontMatrix[2], run.FontMatrix[5]
	m0, m1, m2, m3, m4, m5 := m[0], m[1], m[2], m[3], m[4], m[5]
	baseHash := run.FontID ^ (uint64(run.Flags) << 32) ^ uint64(uint32(qm00)) ^ (uint64(uint32(qm11)) << 16)
	var outlineCache map[uint32]Path
	getOutline := func(gid uint32) Path {
		if run.Outline == nil {
			return Path{}
		}
		if outlineCache != nil {
			if cp, seen := outlineCache[gid]; seen {
				return cp
			}
			var p Path
			if gp, pok := run.Outline(gid); pok {
				p = gp
			}
			outlineCache[gid] = p
			return p
		}
		var p Path
		if gp, pok := run.Outline(gid); pok {
			p = gp
		}
		outlineCache = make(map[uint32]Path, min(len(run.Glyphs), 64))
		outlineCache[gid] = p
		return p
	}
	const batchCap = 64
	var bIX [batchCap]int
	var bIY [batchCap]int
	var bSrc [batchCap]int
	var bSub [batchCap]uint8
	var bKey [batchCap]glyphCacheKey
	var bSlot [batchCap]uint16
	var bBM [batchCap]*glyphBitmap
	var bShardHead [glyphCacheShards]int8
	var bShardNext [batchCap]int8
	glyphs := run.Glyphs
	total := len(glyphs)
	for base := 0; base < total; base += batchCap {
		if err := b.checkContext(); err != nil {
			return err
		}
		end := min(base+batchCap, total)
		count := 0
		var shardMask uint64
		for i := base; i < end; i++ {
			g := glyphs[i]
			gxLocal := g.X + f2
			gyLocal := g.Y + f5
			tx := m0*gxLocal + m1*gyLocal + m2
			ty := m3*gxLocal + m4*gyLocal + m5
			ix, iy, subXY, ok := splitGlyphSubpixel(tx, ty)
			if !ok {
				continue
			}
			key := glyphCacheKey{
				fontID: run.FontID,
				gid:    g.GID,
				flags:  run.Flags,
				qm00:   qm00,
				qm01:   qm01,
				qm10:   qm10,
				qm11:   qm11,
				subXY:  subXY,
				rule:   run.Rule,
			}
			slotIdx := glyphL1RunSlot(baseHash, g.GID, subXY)
			var bm *glyphBitmap
			if ws != nil {
				if e := &ws.glyphL1[slotIdx]; e.valid && e.key == key {
					bm = e.bm
				}
			}
			bIX[count] = ix
			bIY[count] = iy
			bSrc[count] = i
			bSub[count] = subXY
			bKey[count] = key
			bSlot[count] = uint16(slotIdx)
			bBM[count] = bm
			if bm == nil {
				sh := glyphShardIndex(key)
				bit := uint64(1) << sh
				if shardMask&bit == 0 {
					shardMask |= bit
					bShardHead[sh] = -1
				}
				bShardNext[count] = bShardHead[sh]
				bShardHead[sh] = int8(count)
			}
			count++
		}
		if shardMask != 0 {
			for sm := shardMask; sm != 0; {
				sh := bits.TrailingZeros64(sm)
				sm &= sm - 1
				cache.lookupShardChain(sh, bShardHead[sh], &bShardNext, &bKey, &bBM)
			}
			if ws != nil {
				for j := range count {
					if bm := bBM[j]; bm != nil {
						ws.glyphL1[bSlot[j]] = glyphL1Entry{key: bKey[j], bm: bm, valid: true}
						ws.glyphL1Used = true
					}
				}
			}
		}
		for j := range count {
			bm := bBM[j]
			if bm == nil {
				key := bKey[j]
				slotIdx := int(bSlot[j])
				if ws != nil {
					if e := &ws.glyphL1[slotIdx]; e.valid && e.key == key {
						bm = e.bm
					}
				}
				if bm == nil {
					if st.parallel {
						if st.coldByKey != nil {
							if jobIdx, seen := st.coldByKey[key]; seen {
								poolIdx := int32(len(arena.glyphPool))
								arena.glyphPool = append(arena.glyphPool, compiledGlyph{gx: bIX[j], gy: bIY[j]})
								st.coldRefs = append(st.coldRefs, coldGlyphRef{poolIdx: poolIdx, jobIdx: int32(jobIdx)})
								hasPending = true
								continue
							}
						}
						if run.Outline == nil {
							continue
						}
						p := getOutline(key.gid)
						if p.Empty() {
							ebm := cache.put(key, &glyphBitmap{})
							if ws != nil {
								ws.glyphL1[slotIdx] = glyphL1Entry{key: key, bm: ebm, valid: true}
								ws.glyphL1Used = true
							}
							continue
						}
						subMat, pb, nonEmpty, cacheable := prepareGlyphRasterSpec(p, linMat, bSub[j])
						if !cacheable {
							flushBatch()
							emitFallbackFill(glyphs[bSrc[j]], p)
							continue
						}
						if !nonEmpty {
							ebm := cache.put(key, &glyphBitmap{})
							if ws != nil {
								ws.glyphL1[slotIdx] = glyphL1Entry{key: key, bm: ebm, valid: true}
								ws.glyphL1Used = true
							}
							continue
						}
						if st.coldByKey == nil {
							st.coldByKey = make(map[glyphCacheKey]int, 64)
						}
						jobIdx := len(st.coldJobs)
						st.coldByKey[key] = jobIdx
						st.coldJobs = append(st.coldJobs, coldGlyphJob{
							key:    key,
							path:   p,
							subMat: subMat,
							pb:     pb,
							rule:   run.Rule,
							tol:    tol,
						})
						poolIdx := int32(len(arena.glyphPool))
						arena.glyphPool = append(arena.glyphPool, compiledGlyph{gx: bIX[j], gy: bIY[j]})
						st.coldRefs = append(st.coldRefs, coldGlyphRef{poolIdx: poolIdx, jobIdx: int32(jobIdx)})
						hasPending = true
						continue
					}
					if run.Outline == nil {
						continue
					}
					p := getOutline(key.gid)
					if p.Empty() {
						ebm := cache.put(key, &glyphBitmap{})
						if ws != nil {
							ws.glyphL1[slotIdx] = glyphL1Entry{key: key, bm: ebm, valid: true}
							ws.glyphL1Used = true
						}
						continue
					}
					subMat, pb, nonEmpty, cacheable := prepareGlyphRasterSpec(p, linMat, bSub[j])
					if !cacheable {
						flushBatch()
						emitFallbackFill(glyphs[bSrc[j]], p)
						continue
					}
					if !nonEmpty {
						ebm := cache.put(key, &glyphBitmap{})
						if ws != nil {
							ws.glyphL1[slotIdx] = glyphL1Entry{key: key, bm: ebm, valid: true}
							ws.glyphL1Used = true
						}
						continue
					}
					bm = rasterizeAndPutGlyph(cache, key, p, subMat, pb, run.Rule, tol)
					if ws != nil {
						ws.glyphL1[slotIdx] = glyphL1Entry{key: key, bm: bm, valid: true}
						ws.glyphL1Used = true
					}
				}
			}
			if bm == nil || bm.width <= 0 || bm.height <= 0 {
				continue
			}
			ix, iy := bIX[j], bIY[j]
			if !hasPending {
				bx0 := ix + bm.offsetX
				by0 := iy + bm.offsetY
				bx1 := bx0 + bm.width
				by1 := by0 + bm.height
				if bx0 < minX {
					minX = bx0
				}
				if by0 < minY {
					minY = by0
				}
				if bx1 > maxX {
					maxX = bx1
				}
				if by1 > maxY {
					maxY = by1
				}
			}
			arena.glyphPool = append(arena.glyphPool, compiledGlyph{gx: ix, gy: iy, bm: bm})
		}
	}
	flushBatch()
	return nil
}

// expandGlyphRunToFills 将无法走Alpha8位图缓存的字形序列展开为共享着色器资源的精确矢量填充命令
// 入参: st 帧级场景编译上下文, run 字形序列指针, m 设备矩阵, paint 着色器
// 返回: error 预算或底纹编译错误
func expandGlyphRunToFills(st *sceneCompileState, run *GlyphRun, m Matrix, paint Paint) error {
	if run == nil || run.Outline == nil || len(run.Glyphs) == 0 {
		return nil
	}
	b := st.b
	arena := st.arena
	solidCol, paintIdx, baseFlags, err := addCompiledPaint(st, paint, m)
	if err != nil {
		return err
	}
	pathCache := make(map[uint32]Path, min(len(run.Glyphs), 64))
	for i, g := range run.Glyphs {
		if i&63 == 0 {
			if err := b.checkContext(); err != nil {
				return err
			}
		}
		p, seen := pathCache[g.GID]
		if !seen {
			if gp, ok := run.Outline(g.GID); ok {
				p = gp
			}
			pathCache[g.GID] = p
		}
		if p.Empty() {
			continue
		}
		gm := m.Mul(Translate(g.X, g.Y)).Mul(run.FontMatrix)
		bounds := p.Bounds().Transform(gm).Expand(1, 1)
		solidRect, isRect := pathRectTransformed(p, gm)
		flags := baseFlags
		if isRect {
			flags |= opFlagIsRect
		}
		pIdx := int32(len(arena.paths))
		arena.paths = append(arena.paths, compiledPathData{
			path:      p,
			matrix:    gm,
			bounds:    bounds,
			solidRect: solidRect,
		})
		st.out = append(st.out, compiledOp{
			pxBounds:   rectToPixelBounds(bounds),
			solidColor: solidCol,
			dataIdx:    pIdx,
			paintIdx:   paintIdx,
			op:         opFill,
			rule:       run.Rule,
			flags:      flags,
		})
	}
	return nil
}

// computeLayerBounds 单遍预计算每个opPushLayer的配对opPopLayer索引、非隔离背景依赖与紧凑子树设备包围盒
// 入参: ops 展平后的命令列表, arena 冷数据仓库, regionBounds 渲染视口包围盒
func computeLayerBounds(ops []compiledOp, arena *compiledOpArena, regionBounds Rect) {
	type layerFrame struct {
		pushIdx      int
		bounds       Rect
		hasBounds    bool
		hasNonNormal bool
	}
	var stack []layerFrame
	for i := range ops {
		switch ops[i].op {
		case opPushLayer:
			stack = append(stack, layerFrame{pushIdx: i})
		case opPopLayer:
			if len(stack) == 0 {
				continue
			}
			top := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			push := &ops[top.pushIdx]
			ld := &arena.layers[push.dataIdx]
			push.pairIdx = int32(i)
			content := top.bounds
			if !top.hasBounds {
				content = Rect{}
			}
			ld.contentPxBounds = rectToPixelBounds(content)
			b := content
			if ld.layer.BackdropFilter != nil || !blendPreservesZeroSrc(ld.layer.Blend) || (ld.layer.Filter != nil && !isZeroPreservingLocalFilter(ld.layer.Filter)) {
				b = regionBounds
			} else if ld.layer.Filter != nil && !b.Empty() {
				if fm, ok := filterLocalMargin(ld.layer.Filter); ok {
					if fm > 0 {
						b = b.Expand(float64(fm), float64(fm)).Intersect(regionBounds)
					}
				} else {
					b = regionBounds
				}
			}
			if ld.layer.Bounds != nil && !b.Empty() {
				b = b.Intersect(ld.layer.Bounds.Transform(ld.matrix).Expand(1, 1))
			}
			if !ld.layer.Clip.Empty() && !b.Empty() {
				b = b.Intersect(ld.layer.Clip.Bounds().Transform(ld.matrix).Expand(1, 1))
			}
			ld.bounds = b
			push.pxBounds = rectToPixelBounds(b)
			if !ld.layer.Isolated && !ld.layer.Knockout && top.hasNonNormal && ld.layer.needsOffscreen() {
				push.flags |= opFlagNeedsBackdrop
			}
			if len(stack) > 0 {
				parent := &stack[len(stack)-1]
				if ld.layer.Blend != BlendNormal || (!ld.layer.Isolated && (top.hasNonNormal || ld.layer.Knockout)) {
					parent.hasNonNormal = true
				}
				if !b.Empty() {
					if !parent.hasBounds {
						parent.bounds = b
						parent.hasBounds = true
					} else {
						parent.bounds = parent.bounds.Union(b)
					}
				}
			}
		case opFill, opDrawImage, opDrawMask, opDrawGlyphRun:
			if len(stack) > 0 {
				top := &stack[len(stack)-1]
				if ops[i].blend != BlendNormal {
					top.hasNonNormal = true
				}
				var ob Rect
				switch ops[i].op {
				case opFill:
					ob = arena.paths[ops[i].dataIdx].bounds
				case opDrawImage, opDrawMask:
					ob = arena.images[ops[i].dataIdx].bounds
				case opDrawGlyphRun:
					ob = arena.glyphs[ops[i].dataIdx].bounds
				}
				if !ob.Empty() {
					if !top.hasBounds {
						top.bounds = ob
						top.hasBounds = true
					} else {
						top.bounds = top.bounds.Union(ob)
					}
				}
			}
		}
	}
	for _, rem := range stack {
		ops[rem.pushIdx].pairIdx = int32(len(ops) - 1)
		arena.layers[ops[rem.pushIdx].dataIdx].bounds = regionBounds
		ops[rem.pushIdx].pxBounds = rectToPixelBounds(regionBounds)
	}
}

// expandPixelRect 将像素矩形向四周安全外扩指定边距并限制在防溢出边界内
// 入参: r 原始像素矩形, m 外扩像素数
// 返回: image.Rectangle 外扩后的像素矩形
func expandPixelRect(r image.Rectangle, m int) image.Rectangle {
	if r.Empty() || m <= 0 {
		return r
	}
	const lim = 1_000_000_000
	return image.Rect(
		max(r.Min.X-m, -lim),
		max(r.Min.Y-m, -lim),
		min(r.Max.X+m, lim),
		min(r.Max.Y+m, lim),
	)
}

// renderTile 在单个瓦片矩形内顺序执行命中的命令区间并处理嵌套图层合成、LocalFilter局部邻域离屏、帧级展平路径复用与工作区缓冲复用
// 入参: b 预算跟踪器, ws 瓦片工作区, ops 已展平热头列表, arena 冷数据仓库, spans 该瓦片命中的命令区间列表, dst 目标表面, dstOrigin 目标表面设备原点, frameRegion 整帧渲染视口矩形, tileRect 瓦片像素矩形, tileRow 当前瓦片行号(无分桶为-1), opts 渲染选项
// 返回: error 渲染或取消错误
func renderTile(b *budget, ws *tileWorkspace, ops []compiledOp, arena *compiledOpArena, spans []tileOpSpan, dst *Surface, dstOrigin image.Point, frameRegion, tileRect image.Rectangle, tileRow int, opts RenderOptions) error {
	if tileRect.Empty() || len(spans) == 0 {
		return nil
	}
	ras := ws.ras
	tol := opts.Tolerance
	if tol <= 0 {
		tol = 0.25
	}
	curTarget := dst
	curOrigin := dstOrigin
	curTileRect := tileRect
	curTileRow := tileRow
	curFrameClip := frameRegion
	curClip := tileRect
	var curMask []byte
	var curFloatClip Rect
	var curFloatInner image.Rectangle
	hasFloatClip := false
	floatClipOwner := -1
	var curKnockout *knockoutState
	var curNonIso *nonIsolatedGroup
	var curTracker *shapeTracker
	stack := ws.layerStack[:0]
	ensureFloatMask := func() error {
		if !hasFloatClip || curMask != nil {
			return nil
		}
		if floatClipOwner >= 0 && floatClipOwner < len(stack) && stack[floatClipOwner].lazyMask != nil {
			curMask = stack[floatClipOwner].lazyMask
			return nil
		}
		maskBuf, maskPoolBuf, maskBytes, err := allocTileMask(b, ws, curTileRect)
		if err != nil {
			return err
		}
		fillAxisAlignedRectMask(curFloatClip, curTileRect, curTileRect, maskBuf, nil)
		if floatClipOwner >= 0 && floatClipOwner < len(stack) {
			stack[floatClipOwner].ownMaskBuf = maskPoolBuf
			stack[floatClipOwner].lazyMask = maskBuf
			stack[floatClipOwner].memBytes += maskBytes
		}
		curMask = maskBuf
		return nil
	}
	defer func() {
		if ws.maskUsed != 0 {
			ws.clearSoftMasks(b)
		}
		if len(stack) > 0 {
			for i := len(stack) - 1; i >= 0; i-- {
				releaseLayerBuffers(b, ws, &stack[i])
			}
			clear(stack)
			ws.layerStack = stack[:0]
		}
	}()
	step := 0
	for _, sp := range spans {
		for i := sp.start; i < sp.end; i++ {
			step++
			if step&63 == 0 {
				if err := b.checkContext(); err != nil {
					return err
				}
			}
			cmd := &ops[i]
			switch cmd.op {
			case opPushLayer:
				ld := &arena.layers[cmd.dataIdx]
				if ld.layer.BackdropFilter == nil && (curClip.Empty() || !cmd.pxBounds.Overlaps(curTileRect)) {
					if int(cmd.pairIdx) > i {
						i = int(cmd.pairIdx)
						continue
					}
				}
				st := tileLayerState{
					spec:             ld.layer,
					maskLUT:          ld.maskLUT,
					matrix:           ld.matrix,
					clipRect:         curClip,
					prevTileRect:     curTileRect,
					prevFrameClip:    curFrameClip,
					prevTileRow:      curTileRow,
					prevMask:         curMask,
					prevTarget:       curTarget,
					prevOrigin:       curOrigin,
					prevKnockout:     curKnockout,
					prevNonIsolated:  curNonIso,
					prevTracker:      curTracker,
					prevFloatClip:    curFloatClip,
					prevFloatInner:   curFloatInner,
					prevFloatOwner:   floatClipOwner,
					prevHasFloatClip: hasFloatClip,
				}
				if curClip.Empty() {
					st.skipped = true
					stack = append(stack, st)
					continue
				}
				hasNonPointFilter := ld.layer.Filter != nil && !isPointFilter(ld.layer.Filter)
				if isPointFilter(ld.layer.Filter) && ld.layer.BackdropFilter == nil && !cmd.pxBounds.Empty() {
					curClip = curClip.Intersect(cmd.pxBounds)
					curFrameClip = curFrameClip.Intersect(cmd.pxBounds)
				}
				if ld.layer.Bounds != nil && !curClip.Empty() {
					curClip = curClip.Intersect(ld.layerBounds)
					if !hasNonPointFilter {
						curFrameClip = curFrameClip.Intersect(ld.layerBounds)
					}
				}
				needOffscreen := ld.layer.needsOffscreen() || curKnockout != nil
				if !ld.layer.Clip.Empty() && !curClip.Empty() {
					curClip = curClip.Intersect(ld.clipBounds)
					if !hasNonPointFilter {
						curFrameClip = curFrameClip.Intersect(ld.clipBounds)
					}
					if !curClip.Empty() {
						if ld.hasClipAxis {
							curClip = curClip.Intersect(ld.clipAxisRect)
							if !hasNonPointFilter {
								curFrameClip = curFrameClip.Intersect(ld.clipAxisRect)
							}
						} else if ld.hasClipFloat {
							if needOffscreen {
								if !curClip.In(ld.clipInnerRect) {
									if hasFloatClip && curMask == nil && !curClip.In(curFloatInner) {
										if err := ensureFloatMask(); err != nil {
											releaseLayerBuffers(b, ws, &st)
											return err
										}
									}
									maskBuf, maskPoolBuf, maskBytes, err := allocTileMask(b, ws, curTileRect)
									if err != nil {
										releaseLayerBuffers(b, ws, &st)
										return err
									}
									st.ownMaskBuf = maskPoolBuf
									st.memBytes += maskBytes
									fillAxisAlignedRectMask(ld.clipFloatRect, curClip, curTileRect, maskBuf, curMask)
									st.layerMask = maskBuf
								}
							} else if curMask == nil && !hasFloatClip {
								if !curClip.In(ld.clipInnerRect) {
									curFloatClip = ld.clipFloatRect
									curFloatInner = ld.clipInnerRect
									hasFloatClip = true
									floatClipOwner = len(stack)
								}
							} else if curMask == nil && hasFloatClip {
								if curClip.In(ld.clipInnerRect) {
								} else if curClip.In(curFloatInner) {
									curFloatClip = ld.clipFloatRect
									curFloatInner = ld.clipInnerRect
									floatClipOwner = len(stack)
								} else {
									if err := ensureFloatMask(); err != nil {
										releaseLayerBuffers(b, ws, &st)
										return err
									}
									maskBuf, maskPoolBuf, maskBytes, err := allocTileMask(b, ws, curTileRect)
									if err != nil {
										releaseLayerBuffers(b, ws, &st)
										return err
									}
									st.ownMaskBuf = maskPoolBuf
									st.memBytes += maskBytes
									fillAxisAlignedRectMask(ld.clipFloatRect, curClip, curTileRect, maskBuf, curMask)
									curMask = maskBuf
									hasFloatClip = false
									floatClipOwner = -1
								}
							} else if !curClip.In(ld.clipInnerRect) {
								maskBuf, maskPoolBuf, maskBytes, err := allocTileMask(b, ws, curTileRect)
								if err != nil {
									releaseLayerBuffers(b, ws, &st)
									return err
								}
								st.ownMaskBuf = maskPoolBuf
								st.memBytes += maskBytes
								fillAxisAlignedRectMask(ld.clipFloatRect, curClip, curTileRect, maskBuf, curMask)
								curMask = maskBuf
							}
						} else {
							if hasFloatClip && curMask == nil && !curClip.In(curFloatInner) {
								if err := ensureFloatMask(); err != nil {
									releaseLayerBuffers(b, ws, &st)
									return err
								}
							}
							maskBuf, maskPoolBuf, maskBytes, err := allocTileMask(b, ws, curTileRect)
							if err != nil {
								releaseLayerBuffers(b, ws, &st)
								return err
							}
							st.ownMaskBuf = maskPoolBuf
							st.memBytes += maskBytes
							ras.reset(curClip)
							if curTileRow >= 0 && ld.clipFlat != nil {
								ras.addFlatPathRow(ld.clipFlat, curTileRow)
							} else {
								ras.addPath(ld.layer.Clip, ld.matrix, tol)
							}
							if err := b.addEdges(int64(ras.cellCount())); err != nil {
								releaseLayerBuffers(b, ws, &st)
								return err
							}
							tw := curTileRect.Dx()
							ras.sweepToAlphaMask(ld.layer.ClipRule, maskBuf, tw, curTileRect.Min, curMask)
							if needOffscreen {
								st.layerMask = maskBuf
							} else {
								curMask = maskBuf
								hasFloatClip = false
								floatClipOwner = -1
							}
						}
					}
				}
				if curClip.Empty() {
					releaseLayerBuffers(b, ws, &st)
					curClip = st.clipRect
					curFrameClip = st.prevFrameClip
					curMask = st.prevMask
					curFloatClip = st.prevFloatClip
					curFloatInner = st.prevFloatInner
					hasFloatClip = st.prevHasFloatClip
					floatClipOwner = st.prevFloatOwner
					if int(cmd.pairIdx) > i {
						i = int(cmd.pairIdx)
						continue
					}
					st.skipped = true
					stack = append(stack, st)
					continue
				}
				if needOffscreen {
					if st.layerMask == nil {
						if curMask != nil {
							st.layerMask = curMask
						} else if hasFloatClip && !curClip.In(curFloatInner) {
							if err := ensureFloatMask(); err != nil {
								releaseLayerBuffers(b, ws, &st)
								return err
							}
							st.layerMask = curMask
						}
					}
					parentBounds := image.Rect(st.prevOrigin.X, st.prevOrigin.Y, st.prevOrigin.X+st.prevTarget.Width, st.prevOrigin.Y+st.prevTarget.Height)
					st.outClip = curClip.Intersect(parentBounds)
					offRect := st.outClip
					nonPointFilter := !isPointFilter(ld.layer.Filter) || ld.layer.BackdropFilter != nil
					needsBackdrop := ld.layer.BackdropFilter != nil || (ld.layer.Knockout && !ld.layer.Isolated) || cmd.flags&opFlagNeedsBackdrop != 0
					if ld.layer.BackdropFilter != nil {
						bm, bOk := filterLocalMargin(ld.layer.BackdropFilter)
						fm, fOk := filterLocalMargin(ld.layer.Filter)
						if bOk && fOk {
							offRect = expandPixelRect(st.outClip, max(bm, fm)).Intersect(frameRegion).Intersect(parentBounds)
						} else {
							offRect = curTileRect.Intersect(parentBounds)
						}
					} else if !isPointFilter(ld.layer.Filter) {
						if fm, ok := filterLocalMargin(ld.layer.Filter); ok {
							if ld.layer.Blend == BlendNormal && isZeroPreservingLocalFilter(ld.layer.Filter) && curKnockout == nil && curNonIso == nil && curTracker == nil && !needsBackdrop {
								compactOff := expandPixelRect(ld.contentPxBounds, fm).Intersect(frameRegion)
								st.outClip = st.outClip.Intersect(compactOff)
								if st.outClip.Empty() {
									releaseLayerBuffers(b, ws, &st)
									curClip = st.clipRect
									curFrameClip = st.prevFrameClip
									curMask = st.prevMask
									curFloatClip = st.prevFloatClip
									curFloatInner = st.prevFloatInner
									hasFloatClip = st.prevHasFloatClip
									floatClipOwner = st.prevFloatOwner
									if int(cmd.pairIdx) > i {
										i = int(cmd.pairIdx)
										continue
									}
									st.skipped = true
									stack = append(stack, st)
									continue
								}
								offRect = expandPixelRect(st.outClip, fm).Intersect(compactOff)
							} else {
								offRect = expandPixelRect(st.outClip, fm).Intersect(frameRegion)
							}
						} else {
							offRect = curTileRect
						}
						if needsBackdrop {
							offRect = offRect.Intersect(parentBounds)
						}
					}
					if offRect.Empty() || st.outClip.Empty() {
						releaseLayerBuffers(b, ws, &st)
						curClip = st.clipRect
						curFrameClip = st.prevFrameClip
						curMask = st.prevMask
						curFloatClip = st.prevFloatClip
						curFloatInner = st.prevFloatInner
						hasFloatClip = st.prevHasFloatClip
						floatClipOwner = st.prevFloatOwner
						if int(cmd.pairIdx) > i {
							i = int(cmd.pairIdx)
							continue
						}
						st.skipped = true
						stack = append(stack, st)
						continue
					}
					if ld.layer.BackdropFilter != nil && !st.outClip.Empty() {
						var softMask *Surface
						maskLUT := st.maskLUT
						if ld.layer.Mask != nil {
							var smErr error
							softMask, smErr = ws.lookupSoftMask(b, ld.layer.Mask, ld.matrix, st.outClip)
							if smErr != nil {
								releaseLayerBuffers(b, ws, &st)
								return smErr
							}
							if maskLUT == nil && ld.layer.Mask.Transfer != nil {
								maskLUT = compileSoftMaskLUT(ld.layer.Mask)
								st.maskLUT = maskLUT
							}
						}
						bdOutMem, bdScratchMem, bdOK := filterTempMemBytes(ld.layer.BackdropFilter, offRect.Dx(), offRect.Dy(), st.prevTarget.Format)
						if !bdOK || bdOutMem > math.MaxInt64-bdScratchMem {
							releaseLayerBuffers(b, ws, &st)
							return ErrLimit
						}
						bdExtra := bdOutMem + bdScratchMem
						if err := b.addMemory(bdExtra); err != nil {
							releaseLayerBuffers(b, ws, &st)
							return err
						}
						bdErr := applyBackdropFilter(b, ld.layer.BackdropFilter, st.prevTarget, st.prevOrigin, offRect, st.prevTileRect, st.outClip, softMask, st.outClip.Min, ld.layer.Mask, maskLUT, st.layerMask)
						b.releaseMemory(bdExtra)
						if bdErr != nil {
							releaseLayerBuffers(b, ws, &st)
							return bdErr
						}
					}
					off, buf, offBytes, err := allocTileOffscreen(b, ws, offRect, dst.Format, dst.Space)
					if err != nil {
						releaseLayerBuffers(b, ws, &st)
						return err
					}
					st.memBytes += offBytes
					st.offscreen = off
					st.offRect = offRect
					st.ownOffBuf = buf
					if ld.layer.Knockout {
						shapeSlice, shapeBuf, shapeBytes, serr := allocTileFloat(b, ws, offRect.Dx(), offRect.Dy())
						if serr != nil {
							releaseLayerBuffers(b, ws, &st)
							return serr
						}
						st.memBytes += shapeBytes
						st.ownKnockoutBuf = shapeBuf
						var ks *knockoutState
						if shapeBuf != nil {
							ks = &shapeBuf.knockout
							*ks = knockoutState{isolated: ld.layer.Isolated, origin: offRect.Min, width: offRect.Dx(), shape: shapeSlice}
						} else {
							ks = &knockoutState{isolated: ld.layer.Isolated, origin: offRect.Min, width: offRect.Dx(), shape: shapeSlice}
						}
						if !ld.layer.Isolated {
							back, backBuf, backBytes, berr := allocTileOffscreen(b, ws, offRect, dst.Format, dst.Space)
							if berr != nil {
								releaseLayerBuffers(b, ws, &st)
								return berr
							}
							st.memBytes += backBytes
							st.ownBackBuf = backBuf
							st.ownBackSurf = back
							copySurfaceRegion(back, st.prevTarget, offRect, st.prevOrigin)
							copySurfaceRegion(off, back, image.Rect(0, 0, off.Width, off.Height), image.Point{})
							ks.backdrop = back
						}
						st.knockout = ks
						curKnockout = ks
						curNonIso = nil
						curTracker = nil
					} else if cmd.flags&opFlagNeedsBackdrop != 0 {
						back, backBuf, backBytes, berr := allocTileOffscreen(b, ws, offRect, dst.Format, dst.Space)
						if berr != nil {
							releaseLayerBuffers(b, ws, &st)
							return berr
						}
						st.memBytes += backBytes
						st.ownBackBuf = backBuf
						st.ownBackSurf = back
						copySurfaceRegion(back, st.prevTarget, offRect, st.prevOrigin)
						copySurfaceRegion(off, back, image.Rect(0, 0, off.Width, off.Height), image.Point{})
						var ng *nonIsolatedGroup
						if ld.layer.Blend != BlendNormal || (curNonIso != nil && len(curNonIso.alpha) > 0) {
							alphaSlice, alphaBuf, alphaBytes, aerr := allocTileFloat(b, ws, offRect.Dx(), offRect.Dy())
							if aerr != nil {
								releaseLayerBuffers(b, ws, &st)
								return aerr
							}
							st.memBytes += alphaBytes
							st.ownAlphaBuf = alphaBuf
							if alphaBuf != nil {
								ng = &alphaBuf.nonIso
								*ng = nonIsolatedGroup{origin: offRect.Min, width: offRect.Dx(), backdrop: back, alpha: alphaSlice}
							} else {
								ng = &nonIsolatedGroup{origin: offRect.Min, width: offRect.Dx(), backdrop: back, alpha: alphaSlice}
							}
						} else {
							ng = &nonIsolatedGroup{origin: offRect.Min, width: offRect.Dx(), backdrop: back}
						}
						st.nonIsolated = ng
						if curKnockout != nil || curTracker != nil {
							trSlice, trBuf, trBytes, terr := allocTileFloat(b, ws, offRect.Dx(), offRect.Dy())
							if terr != nil {
								releaseLayerBuffers(b, ws, &st)
								return terr
							}
							st.memBytes += trBytes
							st.ownTrackerBuf = trBuf
							if trBuf != nil {
								st.tracker = &trBuf.tracker
								*st.tracker = shapeTracker{origin: offRect.Min, width: offRect.Dx(), shape: trSlice}
							} else {
								st.tracker = &shapeTracker{origin: offRect.Min, width: offRect.Dx(), shape: trSlice}
							}
							curTracker = st.tracker
						}
						curKnockout = nil
						curNonIso = ng
					} else if curKnockout != nil || curTracker != nil {
						trSlice, trBuf, trBytes, terr := allocTileFloat(b, ws, offRect.Dx(), offRect.Dy())
						if terr != nil {
							releaseLayerBuffers(b, ws, &st)
							return terr
						}
						st.memBytes += trBytes
						st.ownTrackerBuf = trBuf
						if trBuf != nil {
							st.tracker = &trBuf.tracker
							*st.tracker = shapeTracker{origin: offRect.Min, width: offRect.Dx(), shape: trSlice}
						} else {
							st.tracker = &shapeTracker{origin: offRect.Min, width: offRect.Dx(), shape: trSlice}
						}
						curKnockout = nil
						curNonIso = nil
						curTracker = st.tracker
					} else {
						curNonIso = nil
					}
					if hasNonPointFilter {
						if !offRect.In(curTileRect) {
							curTileRow = -1
						}
						curTileRect = offRect
						curClip = offRect
						curFrameClip = frameRegion
					} else if nonPointFilter && offRect != curTileRect {
						if !offRect.In(curTileRect) {
							curTileRow = -1
						}
						curTileRect = offRect
						curClip = offRect.Intersect(curFrameClip)
					}
					curTarget = off
					curOrigin = offRect.Min
					curMask = nil
					hasFloatClip = false
					floatClipOwner = -1
				}
				stack = append(stack, st)
			case opPopLayer:
				if len(stack) == 0 {
					continue
				}
				st := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				if st.offscreen != nil && !st.skipped {
					outClip := st.outClip
					prevTile := st.prevTileRect
					src := st.offscreen
					if st.spec.Filter != nil {
						outMem, scratchMem, memOK := filterTempMemBytes(st.spec.Filter, src.Width, src.Height, src.Format)
						if !memOK || outMem > math.MaxInt64-scratchMem {
							releaseLayerBuffers(b, ws, &st)
							return ErrLimit
						}
						if err := b.addMemory(outMem + scratchMem); err != nil {
							releaseLayerBuffers(b, ws, &st)
							return err
						}
						var (
							filtered *Surface
							err      error
						)
						if pf, ok := st.spec.Filter.(pooledFilter); ok {
							filtered, err = pf.applyPooled(b.ctx, src)
							if err == nil && filtered != nil {
								st.ownFilterSurf = filtered
							}
						} else {
							filtered, err = st.spec.Filter.Apply(b.ctx, src)
						}
						b.releaseMemory(scratchMem)
						if err != nil {
							b.releaseMemory(outMem)
							releaseLayerBuffers(b, ws, &st)
							return err
						}
						if filtered != nil {
							st.memBytes += outMem
							src = filtered
						} else {
							b.releaseMemory(outMem)
						}
					}
					if !outClip.Empty() {
						var softMask *Surface
						maskLUT := st.maskLUT
						if st.spec.Mask != nil {
							var err error
							softMask, err = ws.lookupSoftMask(b, st.spec.Mask, st.matrix, outClip)
							if err != nil {
								releaseLayerBuffers(b, ws, &st)
								return err
							}
							if maskLUT == nil && st.spec.Mask.Transfer != nil {
								maskLUT = compileSoftMaskLUT(st.spec.Mask)
							}
						}
						maskOrigin := outClip.Min
						if st.prevKnockout != nil {
							var childShape []float32
							var childBackdrop *Surface
							if st.knockout != nil {
								childShape = st.knockout.shape
								if !st.knockout.isolated {
									childBackdrop = st.knockout.backdrop
								}
							} else if st.tracker != nil {
								childShape = st.tracker.shape
								if st.nonIsolated != nil {
									childBackdrop = st.nonIsolated.backdrop
								}
							}
							compositeIntoKnockout(src, st.offRect, childShape, childBackdrop, st.prevKnockout, st.prevTarget, prevTile, outClip, st.spec.effectiveOpacity(), st.spec.Blend, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
						} else if st.knockout != nil && !st.spec.Isolated {
							compositeNonIsolatedKnockout(src, st.offRect, st.knockout, st.prevTarget, st.prevOrigin, prevTile, outClip, st.spec.effectiveOpacity(), st.spec.Blend, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
						} else if st.nonIsolated != nil {
							compositeNonIsolatedGroup(src, st.offRect, st.nonIsolated, st.prevTarget, st.prevOrigin, prevTile, outClip, st.spec.effectiveOpacity(), st.spec.Blend, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
						} else {
							compositeOffscreen(src, st.offRect.Min, st.prevTarget, st.prevOrigin, prevTile, outClip, st.spec.effectiveOpacity(), st.spec.Blend, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
						}
						if st.prevNonIsolated != nil && len(st.prevNonIsolated.alpha) > 0 {
							var childAlpha []float32
							if st.nonIsolated != nil {
								childAlpha = st.nonIsolated.alpha
							}
							mergeNonIsolatedAlpha(st.prevNonIsolated, src, childAlpha, st.offRect, prevTile, outClip, st.spec.effectiveOpacity(), softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
						}
						if st.prevTracker != nil {
							var childShape []float32
							if st.knockout != nil {
								childShape = st.knockout.shape
							} else if st.tracker != nil {
								childShape = st.tracker.shape
							}
							mergeChildShape(st.prevTracker, childShape, st.offRect, prevTile, outClip, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
						}
					}
				}
				curTarget = st.prevTarget
				curOrigin = st.prevOrigin
				curTileRect = st.prevTileRect
				curTileRow = st.prevTileRow
				curFrameClip = st.prevFrameClip
				curClip = st.clipRect
				curMask = st.prevMask
				curFloatClip = st.prevFloatClip
				curFloatInner = st.prevFloatInner
				hasFloatClip = st.prevHasFloatClip
				floatClipOwner = st.prevFloatOwner
				if hasFloatClip && curMask == nil && floatClipOwner >= 0 && floatClipOwner < len(stack) && stack[floatClipOwner].lazyMask != nil {
					curMask = stack[floatClipOwner].lazyMask
				}
				curKnockout = st.prevKnockout
				curNonIso = st.prevNonIsolated
				curTracker = st.prevTracker
				releaseLayerBuffers(b, ws, &st)
			case opFill:
				drawClip := curClip.Intersect(cmd.pxBounds)
				if drawClip.Empty() {
					continue
				}
				opMask := curMask
				if opMask == nil && hasFloatClip && !drawClip.In(curFloatInner) {
					if err := ensureFloatMask(); err != nil {
						return err
					}
					opMask = curMask
				}
				pd := &arena.paths[cmd.dataIdx]
				if cmd.flags&opFlagIsRect != 0 && curKnockout == nil && curTracker == nil && !(curNonIso != nil && len(curNonIso.alpha) > 0) && cmd.paintIdx < 0 && curTarget.Format == PixelRGBA8Premul && curTarget.Space.IsSRGB() {
					if err := b.addEdges(4); err != nil {
						return err
					}
					fillAxisAlignedRectRGBA8(pd.solidRect, cmd.solidColor, cmd.blend, curTarget, curOrigin, curTileRect, drawClip, opMask, opts.HDRPeakNits)
					continue
				}
				ras.reset(drawClip)
				if curTileRow >= 0 && pd.flatPath != nil {
					ras.addFlatPathRow(pd.flatPath, curTileRow)
				} else {
					ras.addPath(pd.path, pd.matrix, tol)
				}
				if err := b.addEdges(int64(ras.cellCount())); err != nil {
					return err
				}
				fillRasterSpans(ras, cmd, arena, curTarget, curOrigin, curTileRect, opMask, curKnockout, curNonIso, curTracker, opts)
			case opDrawGlyphRun:
				drawClip := curClip.Intersect(cmd.pxBounds)
				if drawClip.Empty() {
					continue
				}
				if curMask == nil && hasFloatClip && !drawClip.In(curFloatInner) {
					if curKnockout == nil && curTracker == nil && !(curNonIso != nil && len(curNonIso.alpha) > 0) && curTarget.Format == PixelRGBA8Premul && curTarget.Space.IsSRGB() {
						drawCompiledGlyphRunFloatClip(cmd, arena, &arena.glyphs[cmd.dataIdx], curTarget, curOrigin, curTileRect, drawClip, curFloatClip, curFloatInner, opts)
						continue
					}
					if err := ensureFloatMask(); err != nil {
						return err
					}
				}
				drawCompiledGlyphRun(cmd, arena, &arena.glyphs[cmd.dataIdx], curTarget, curOrigin, curTileRect, drawClip, curMask, curKnockout, curNonIso, curTracker, opts)
			case opDrawImage:
				img := &arena.images[cmd.dataIdx]
				if cmd.flags&opFlagHasInv == 0 || img.surface == nil {
					continue
				}
				drawClip := curClip.Intersect(cmd.pxBounds)
				if drawClip.Empty() {
					continue
				}
				opMask := curMask
				if opMask == nil && hasFloatClip && !drawClip.In(curFloatInner) {
					if err := ensureFloatMask(); err != nil {
						return err
					}
					opMask = curMask
				}
				drawTransformedImage(cmd, img, curTarget, curOrigin, curTileRect, drawClip, opMask, curKnockout, curNonIso, curTracker)
			case opDrawMask:
				img := &arena.images[cmd.dataIdx]
				if cmd.flags&opFlagHasInv == 0 || img.surface == nil {
					continue
				}
				drawClip := curClip.Intersect(cmd.pxBounds)
				if drawClip.Empty() {
					continue
				}
				opMask := curMask
				if opMask == nil && hasFloatClip && !drawClip.In(curFloatInner) {
					if err := ensureFloatMask(); err != nil {
						return err
					}
					opMask = curMask
				}
				drawTransformedMask(cmd, img, arena, curTarget, curOrigin, curTileRect, drawClip, opMask, curKnockout, curNonIso, curTracker, opts)
			}
		}
	}
	return nil
}

// sliceGlyphsByClip 利用扁平Arena中的瓦片范围索引O(1)截取与当前绘制裁剪框相交的连续字形子切片
// 入参: arena 冷数据仓库, gd 编译字形数据, drawClip 当前裁剪矩形
// 返回: []compiledGlyph 相交子切片
func sliceGlyphsByClip(arena *compiledOpArena, gd *compiledGlyphData, drawClip image.Rectangle) []compiledGlyph {
	glyphs := arena.glyphPool[gd.glyphStart:gd.glyphEnd]
	if gd.tileIdx < 0 || len(glyphs) == 0 {
		return glyphs
	}
	ti := &arena.glyphTileIdx[gd.tileIdx]
	var b0, b1 int
	if ti.vertical {
		b0 = (drawClip.Min.Y >> 7) - int(ti.minBucket)
		b1 = ((drawClip.Max.Y - 1) >> 7) - int(ti.minBucket)
	} else {
		b0 = (drawClip.Min.X >> 7) - int(ti.minBucket)
		b1 = ((drawClip.Max.X - 1) >> 7) - int(ti.minBucket)
	}
	nBuckets := int(ti.count)
	if b1 < 0 || b0 >= nBuckets {
		return nil
	}
	if b0 < 0 {
		b0 = 0
	}
	if b1 >= nBuckets {
		b1 = nBuckets - 1
	}
	off := int(ti.off)
	starts := arena.glyphTileStart[off : off+nBuckets]
	ends := arena.glyphTileEnd[off : off+nBuckets]
	if b0 == b1 {
		s, e := int(starts[b0]), int(ends[b0])
		if s >= e {
			return nil
		}
		return glyphs[s:e]
	}
	s := len(glyphs)
	e := 0
	for b := b0; b <= b1; b++ {
		sb := int(starts[b])
		eb := int(ends[b])
		if sb < eb {
			if sb < s {
				s = sb
			}
			if eb > e {
				e = eb
			}
		}
	}
	if s >= e {
		return nil
	}
	return glyphs[s:e]
}

// drawCompiledGlyphRunFloatClip 在轴对齐浮点矩形裁剪下逐字形区分满覆盖核心区与1px亚像素边缘，核心区直通无掩码SIMD
// 入参: cmd 编译后的字形序列热头, arena 冷数据仓库, gd 字形冷数据, target 目标RGBA8表面, origin 目标原点, tileRect 瓦片矩形, drawClip 有效整数裁剪矩形, floatClip 浮点裁剪矩形, floatInner 满覆盖整数核心矩形, opts 渲染选项
func drawCompiledGlyphRunFloatClip(cmd *compiledOp, arena *compiledOpArena, gd *compiledGlyphData, target *Surface, origin image.Point, tileRect, drawClip image.Rectangle, floatClip Rect, floatInner image.Rectangle, opts RenderOptions) {
	glyphs := sliceGlyphsByClip(arena, gd, drawClip)
	if len(glyphs) == 0 {
		return
	}
	col := cmd.solidColor
	if opts.HDRPeakNits > 0 {
		col = ToneMapHDR(col, opts.HDRPeakNits)
	}
	px := col.ToRGBA8()
	blend := cmd.blend
	if px.A == 0 && blend == BlendNormal {
		return
	}
	if blend == BlendNormal && px.A == 255 {
		var batch [64]glyphBlitItem
		nb := 0
		dstData := target.Data
		dstStride := target.Stride
		for _, g := range glyphs {
			bm := g.bm
			x0 := g.gx + bm.offsetX
			y0 := g.gy + bm.offsetY
			gb := image.Rect(x0, y0, x0+bm.width, y0+bm.height).Intersect(drawClip)
			if gb.Empty() {
				continue
			}
			if gb.In(floatInner) {
				dstOff := (gb.Min.Y-origin.Y)*dstStride + (gb.Min.X-origin.X)*4
				srcOff := (gb.Min.Y-y0)*bm.width + (gb.Min.X - x0)
				batch[nb] = glyphBlitItem{
					dst:         &dstData[dstOff],
					alpha:       &bm.alpha[srcOff],
					alphaStride: bm.width,
					w:           gb.Max.X - gb.Min.X,
					h:           gb.Max.Y - gb.Min.Y,
				}
				nb++
				if nb == len(batch) {
					simdBlitGlyphRunSolid(batch[:nb], dstStride, px.R, px.G, px.B, target.Opaque)
					nb = 0
				}
				continue
			}
			if nb > 0 {
				simdBlitGlyphRunSolid(batch[:nb], dstStride, px.R, px.G, px.B, target.Opaque)
				nb = 0
			}
			blitGlyphAlpha8FloatClipRGBA8(target, origin, drawClip, floatClip, g.gx, g.gy, bm, px, blend)
		}
		if nb > 0 {
			simdBlitGlyphRunSolid(batch[:nb], dstStride, px.R, px.G, px.B, target.Opaque)
		}
		return
	}
	for _, g := range glyphs {
		bm := g.bm
		x0 := g.gx + bm.offsetX
		y0 := g.gy + bm.offsetY
		gb := image.Rect(x0, y0, x0+bm.width, y0+bm.height).Intersect(drawClip)
		if gb.Empty() {
			continue
		}
		if gb.In(floatInner) {
			blitGlyphAlpha8RGBA8(target, origin, tileRect, drawClip, nil, g.gx, g.gy, bm, px, blend)
			continue
		}
		blitGlyphAlpha8FloatClipRGBA8(target, origin, drawClip, floatClip, g.gx, g.gy, bm, px, blend)
	}
}

// floatRectInnerPixels 计算轴对齐浮点矩形内部覆盖率恒为255的最大整数像素核心矩形
// 入参: r 轴对齐浮点矩形
// 返回: image.Rectangle 满覆盖整数像素核心矩形
func floatRectInnerPixels(r Rect) image.Rectangle {
	if r.Empty() {
		return image.Rectangle{}
	}
	const lim = 1e9
	minX := min(max(r.Min.X, -lim), lim)
	minY := min(max(r.Min.Y, -lim), lim)
	maxX := min(max(r.Max.X, -lim), lim)
	maxY := min(max(r.Max.Y, -lim), lim)
	fx0 := fastRoundInt64(minX * aaScale)
	fy0 := fastRoundInt64(minY * aaScale)
	fx1 := fastRoundInt64(maxX * aaScale)
	fy1 := fastRoundInt64(maxY * aaScale)
	inMinX := int((fx0 + aaScale - 1) >> aaShift)
	inMinY := int((fy0 + aaScale - 1) >> aaShift)
	inMaxX := int(fx1 >> aaShift)
	inMaxY := int(fy1 >> aaShift)
	if inMinX >= inMaxX || inMinY >= inMaxY {
		return image.Rectangle{}
	}
	return image.Rect(inMinX, inMinY, inMaxX, inMaxY)
}

// fillAxisAlignedRectMask 以与analyticRasterizer逐bit等价的闭式解析覆盖率填充瓦片Alpha8裁剪掩码，可选叠加已有prevMask
// 入参: rect 轴对齐浮点矩形, clip 当前整数裁剪框, tileRect 瓦片矩形, dstMask 目标瓦片掩码, prevMask 可选父级裁剪掩码
func fillAxisAlignedRectMask(rect Rect, clip, tileRect image.Rectangle, dstMask, prevMask []byte) {
	clear(dstMask)
	drawClip := clip.Intersect(tileRect)
	if drawClip.Empty() {
		return
	}
	minYf, maxYf := float64(drawClip.Min.Y), float64(drawClip.Max.Y)
	y0 := max(rect.Min.Y, minYf)
	y1 := min(rect.Max.Y, maxYf)
	if y1 <= y0 {
		return
	}
	fy0 := fastRoundInt64((y0 - minYf) * aaScale)
	fy1 := fastRoundInt64((y1 - minYf) * aaScale)
	if fy0 >= fy1 {
		return
	}
	ey0 := max(int(fy0>>aaShift), 0)
	ey1 := min(int((fy1-1)>>aaShift), drawClip.Dy()-1)
	if ey0 > ey1 {
		return
	}
	minXf, maxXf := float64(drawClip.Min.X), float64(drawClip.Max.X)
	w := drawClip.Dx()
	maxFX := int64(w) << aaShift
	var fx0, fx1 int64
	if rect.Min.X <= minXf {
		fx0 = 0
	} else if rect.Min.X >= maxXf {
		return
	} else {
		fx0 = fastRoundInt64((rect.Min.X - minXf) * aaScale)
	}
	if rect.Max.X >= maxXf {
		fx1 = maxFX
	} else if rect.Max.X <= minXf {
		return
	} else {
		fx1 = fastRoundInt64((rect.Max.X - minXf) * aaScale)
	}
	if fx0 < 0 {
		fx0 = 0
	}
	if fx1 > maxFX {
		fx1 = maxFX
	}
	if fx0 >= fx1 {
		return
	}
	ex0 := int(fx0 >> aaShift)
	rx0 := int32(fx0 & aaMask)
	ex1 := int((fx1 - 1) >> aaShift)
	rx1 := int32(fx1 - (int64(ex1) << aaShift))
	tw := tileRect.Dx()
	offX := drawClip.Min.X - tileRect.Min.X
	offY := drawClip.Min.Y - tileRect.Min.Y
	writeVal := func(rowOff, x int, cov uint8) {
		idx := rowOff + x
		if prevMask != nil {
			dstMask[idx] = uint8(div255(uint32(prevMask[idx]) * uint32(cov)))
			return
		}
		dstMask[idx] = cov
	}
	if ex0 == ex1 {
		wCov := rx1 - rx0
		lx := offX + ex0
		for row := ey0; row <= ey1; row++ {
			yStart := max(fy0, int64(row)<<aaShift)
			yEnd := min(fy1, int64(row+1)<<aaShift)
			if c := rectCoverage256(int32(yEnd-yStart), wCov); c > 0 {
				writeVal((offY+row)*tw, lx, c)
			}
		}
		return
	}
	midStart := ex0
	if rx0 > 0 {
		midStart = ex0 + 1
	}
	midEnd := ex1 + 1
	if rx1 < aaScale {
		midEnd = ex1
	}
	lx := offX + ex0
	rx := offX + ex1
	mx0 := offX + midStart
	mx1 := offX + midEnd
	for row := ey0; row <= ey1; row++ {
		yStart := max(fy0, int64(row)<<aaShift)
		yEnd := min(fy1, int64(row+1)<<aaShift)
		hCov := int32(yEnd - yStart)
		rowOff := (offY + row) * tw
		if rx0 > 0 {
			if c := rectCoverage256(hCov, aaScale-rx0); c > 0 {
				writeVal(rowOff, lx, c)
			}
		}
		if midStart < midEnd {
			if c := rectCoverage256(hCov, aaScale); c > 0 {
				if prevMask == nil {
					dst := dstMask[rowOff+mx0 : rowOff+mx1]
					for i := range dst {
						dst[i] = c
					}
				} else if c == 255 {
					copy(dstMask[rowOff+mx0:rowOff+mx1], prevMask[rowOff+mx0:rowOff+mx1])
				} else {
					for x := mx0; x < mx1; x++ {
						dstMask[rowOff+x] = uint8(div255(uint32(prevMask[rowOff+x]) * uint32(c)))
					}
				}
			}
		}
		if rx1 < aaScale {
			if c := rectCoverage256(hCov, rx1); c > 0 {
				writeVal(rowOff, rx, c)
			}
		}
	}
}

// frameLikelyHighColor 快速静态抽样判断非灰度帧是否包含渐变、PaintImage或累计大面积真彩图片以直接进入低内存流式PNG编码
// 入参: frame 已编译帧对象, region 渲染视口
// 返回: bool 是否应跳过整页调色板探测
func frameLikelyHighColor(frame *preparedRenderFrame, region image.Rectangle) bool {
	if frame == nil || frame.isGray {
		return false
	}
	regionArea := int64(region.Dx()) * int64(region.Dy())
	if regionArea <= 0 {
		return false
	}
	minImgArea := regionArea / 16
	minGradArea := max(int64(4096), regionArea/64)
	var keys [512]uint32
	var used [512]uint8
	uniq := 0
	var imgVisArea int64
	sampleSurface := func(s *Surface) bool {
		if s == nil || (s.Format != PixelRGBA8Premul && s.Format != PixelBGRA8Premul) {
			return false
		}
		if s.Width <= 0 || s.Height <= 0 {
			return false
		}
		stepX := max(1, s.Width/24)
		stepY := max(1, s.Height/24)
		for y := stepY / 2; y < s.Height; y += stepY {
			row := s.Data[y*s.Stride:]
			for x := stepX / 2; x < s.Width; x += stepX {
				k := binary.LittleEndian.Uint32(row[x*4:])
				slot := ((k * 0x9e3779b1) >> 23) & 511
				for {
					if used[slot] == 0 {
						used[slot] = 1
						keys[slot] = k
						uniq++
						if uniq > 256 {
							return true
						}
						break
					}
					if keys[slot] == k {
						break
					}
					slot = (slot + 1) & 511
				}
			}
		}
		return false
	}
	for i := range frame.ops {
		cmd := &frame.ops[i]
		if cmd.op == opDrawImage {
			vis := cmd.pxBounds.Intersect(region)
			visArea := int64(vis.Dx()) * int64(vis.Dy())
			if visArea <= 0 {
				continue
			}
			s := frame.arena.images[cmd.dataIdx].surface
			if s == nil || (s.Format != PixelRGBA8Premul && s.Format != PixelBGRA8Premul) {
				continue
			}
			imgVisArea += visArea
			if s.Width*s.Height >= 4096 && sampleSurface(s) && imgVisArea >= minImgArea {
				return true
			}
			continue
		}
		if cmd.paintIdx < 0 {
			continue
		}
		vis := cmd.pxBounds.Intersect(region)
		visArea := int64(vis.Dx()) * int64(vis.Dy())
		if visArea <= 0 {
			continue
		}
		p := frame.arena.paints[cmd.paintIdx].paint
		switch p.Kind {
		case PaintLinear, PaintRadial, PaintSweep:
			if visArea >= minGradArea && p.Gradient != nil {
				if p.Gradient.Sample != nil {
					return true
				}
				stops := p.Gradient.Stops
				for k := range len(stops) - 1 {
					if stops[k].Color != stops[k+1].Color && stops[k+1].Offset-stops[k].Offset > 1e-3 {
						return true
					}
				}
			}
		case PaintMesh:
			if visArea >= minGradArea && p.Mesh != nil && (len(p.Mesh.Patches) > 0 || len(p.Mesh.Triangles) > 0) {
				return true
			}
		case PaintImage:
			if p.Image != nil && !p.Image.AlphaMask {
				s := p.Image.Surface
				if s != nil && (s.Format == PixelRGBA8Premul || s.Format == PixelBGRA8Premul) {
					imgVisArea += visArea
					if s.Width*s.Height >= 4096 && sampleSurface(s) && imgVisArea >= minImgArea {
						return true
					}
				}
			}
		}
	}
	return imgVisArea >= minImgArea && uniq > 256
}

// frameLikelyHighGray 静态判断全不透明灰阶帧是否含大面积灰阶渐变或8位灰度大图以直接流式输出Gray8
// 入参: frame 已编译帧对象, region 渲染视口
// 返回: bool 是否可直接进入Gray8流式编码
func frameLikelyHighGray(frame *preparedRenderFrame, region image.Rectangle) bool {
	if frame == nil || !frame.isGray {
		return false
	}
	regionArea := int64(region.Dx()) * int64(region.Dy())
	if regionArea <= 0 {
		return false
	}
	minGradArea := max(int64(4096), regionArea/64)
	for i := range frame.ops {
		cmd := &frame.ops[i]
		if cmd.op == opDrawImage {
			s := frame.arena.images[cmd.dataIdx].surface
			if s != nil && (s.Format == PixelGray8 || s.Format == PixelGray16) {
				vis := cmd.pxBounds.Intersect(region)
				if int64(vis.Dx())*int64(vis.Dy()) >= minGradArea {
					return true
				}
			}
			continue
		}
		if cmd.paintIdx < 0 {
			continue
		}
		vis := cmd.pxBounds.Intersect(region)
		if int64(vis.Dx())*int64(vis.Dy()) < minGradArea {
			continue
		}
		p := frame.arena.paints[cmd.paintIdx].paint
		switch p.Kind {
		case PaintLinear, PaintRadial, PaintSweep:
			if p.Gradient != nil {
				if p.Gradient.Sample != nil {
					return true
				}
				stops := p.Gradient.Stops
				for k := range len(stops) - 1 {
					if stops[k].Color != stops[k+1].Color && stops[k+1].Offset-stops[k].Offset > 1e-3 {
						return true
					}
				}
			}
		case PaintMesh:
			if p.Mesh != nil && (len(p.Mesh.Patches) > 0 || len(p.Mesh.Triangles) > 0) {
				return true
			}
		}
	}
	return false
}

// drawCompiledGlyphRun 将已缓存的字形Alpha8位图序列按瓦片范围裁剪并贴图合成至目标表面
// 入参: cmd 编译后的字形序列热头, arena 冷数据仓库, gd 字形冷数据, target 目标表面, origin 目标原点, tileRect 瓦片矩形, drawClip 有效裁剪矩形, clipMask 可选裁剪掩码, ks 可选挖空状态, ng 可选非隔离透明组, tr 可选形状跟踪器, opts 渲染选项
func drawCompiledGlyphRun(cmd *compiledOp, arena *compiledOpArena, gd *compiledGlyphData, target *Surface, origin image.Point, tileRect, drawClip image.Rectangle, clipMask []byte, ks *knockoutState, ng *nonIsolatedGroup, tr *shapeTracker, opts RenderOptions) {
	glyphs := sliceGlyphsByClip(arena, gd, drawClip)
	if len(glyphs) == 0 {
		return
	}
	col := cmd.solidColor
	if opts.HDRPeakNits > 0 && target.Format != PixelRGBA32FPremul {
		col = ToneMapHDR(col, opts.HDRPeakNits)
	}
	blend := cmd.blend
	trackAlpha := ng != nil && len(ng.alpha) > 0
	if ks == nil && tr == nil && !trackAlpha && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() {
		px := col.ToRGBA8()
		if px.A == 0 && blend == BlendNormal {
			return
		}
		if blend == BlendNormal && clipMask == nil && px.A == 255 {
			var batch [64]glyphBlitItem
			nb := 0
			dstData := target.Data
			dstStride := target.Stride
			minX, minY, maxX, maxY := drawClip.Min.X, drawClip.Min.Y, drawClip.Max.X, drawClip.Max.Y
			for _, g := range glyphs {
				bm := g.bm
				x0 := g.gx + bm.offsetX
				y0 := g.gy + bm.offsetY
				x1 := x0 + bm.width
				y1 := y0 + bm.height
				if x0 >= maxX || y0 >= maxY || x1 <= minX || y1 <= minY {
					continue
				}
				dx0 := max(x0, minX)
				dy0 := max(y0, minY)
				dx1 := min(x1, maxX)
				dy1 := min(y1, maxY)
				dstOff := (dy0-origin.Y)*dstStride + (dx0-origin.X)*4
				srcOff := (dy0-y0)*bm.width + (dx0 - x0)
				batch[nb] = glyphBlitItem{
					dst:         &dstData[dstOff],
					alpha:       &bm.alpha[srcOff],
					alphaStride: bm.width,
					w:           dx1 - dx0,
					h:           dy1 - dy0,
				}
				nb++
				if nb == len(batch) {
					simdBlitGlyphRunSolid(batch[:nb], dstStride, px.R, px.G, px.B, target.Opaque)
					nb = 0
				}
			}
			if nb > 0 {
				simdBlitGlyphRunSolid(batch[:nb], dstStride, px.R, px.G, px.B, target.Opaque)
			}
			return
		}
		for _, g := range glyphs {
			bm := g.bm
			x0 := g.gx + bm.offsetX
			y0 := g.gy + bm.offsetY
			if x0 >= drawClip.Max.X || y0 >= drawClip.Max.Y || x0+bm.width <= drawClip.Min.X || y0+bm.height <= drawClip.Min.Y {
				continue
			}
			blitGlyphAlpha8RGBA8(target, origin, tileRect, drawClip, clipMask, g.gx, g.gy, bm, px, blend)
		}
		return
	}
	pm := col.Premul()
	if pm.A <= 0 && ks == nil && tr == nil && blend == BlendNormal {
		return
	}
	tw := tileRect.Dx()
	const inv255 = float32(1.0 / 255.0)
	for _, g := range glyphs {
		bm := g.bm
		x0 := g.gx + bm.offsetX
		y0 := g.gy + bm.offsetY
		draw := image.Rect(x0, y0, x0+bm.width, y0+bm.height).Intersect(drawClip)
		if draw.Empty() {
			continue
		}
		for y := draw.Min.Y; y < draw.Max.Y; y++ {
			dy := y - origin.Y
			aRow := bm.alpha[(y-y0)*bm.width:]
			mRow := (y - tileRect.Min.Y) * tw
			for x := draw.Min.X; x < draw.Max.X; x++ {
				a := aRow[x-x0]
				if a == 0 {
					continue
				}
				if clipMask != nil {
					mc := clipMask[mRow+(x-tileRect.Min.X)]
					if mc == 0 {
						continue
					}
					a = uint8(div255(uint32(a) * uint32(mc)))
					if a == 0 {
						continue
					}
				}
				if ks != nil {
					writeKnockoutPremulPixel(ks, target, x-origin.X, dy, pm, SRGB(), float32(a)*inv255, blend)
					continue
				}
				if tr != nil {
					tr.record(x, y, float32(a)*inv255)
				}
				if pm.A <= 0 && blend == BlendNormal {
					continue
				}
				if trackAlpha && pm.A > 0 {
					ng.recordAlpha(x, y, pm.A*float32(a)*inv255)
				}
				writeBlendedPremulPixelInSpace(target, x-origin.X, dy, pm, SRGB(), a, blend)
			}
		}
	}
}

// rectCoverage256 计算单条轴对齐矩形亚像素宽高覆盖乘积对应的8位抗锯齿覆盖率
// 入参: hCov 垂直亚像素覆盖[0..256], wCov 水平亚像素覆盖[0..256]
// 返回: uint8 8位抗锯齿覆盖率[0..255]
func rectCoverage256(hCov, wCov int32) uint8 {
	cov := (hCov*wCov + (1 << (aaShift - 1))) >> aaShift
	if cov >= 256 {
		return 255
	}
	return uint8(cov)
}

// fillAxisAlignedRectRGBA8 对单条轴对齐纯色矩形执行与analyticRasterizer逐bit等价的解析亚像素直绘
// 入参: rect 设备空间矩形, col 非预乘颜色, blend 混合模式, target 目标RGBA8 sRGB表面, origin 目标原点, tileRect 瓦片矩形, drawClip 裁剪矩形, clipMask 可选裁剪掩码, hdrPeakNits 可选HDR峰值亮度
func fillAxisAlignedRectRGBA8(rect Rect, col Color, blend BlendMode, target *Surface, origin image.Point, tileRect, drawClip image.Rectangle, clipMask []byte, hdrPeakNits float64) {
	if hdrPeakNits > 0 {
		col = ToneMapHDR(col, hdrPeakNits)
	}
	px := col.ToRGBA8()
	if px.A == 0 && blend == BlendNormal {
		return
	}
	minYf, maxYf := float64(drawClip.Min.Y), float64(drawClip.Max.Y)
	y0 := max(rect.Min.Y, minYf)
	y1 := min(rect.Max.Y, maxYf)
	if y1 <= y0 {
		return
	}
	fy0 := fastRoundInt64((y0 - minYf) * aaScale)
	fy1 := fastRoundInt64((y1 - minYf) * aaScale)
	if fy0 >= fy1 {
		return
	}
	ey0 := max(int(fy0>>aaShift), 0)
	ey1 := min(int((fy1-1)>>aaShift), drawClip.Dy()-1)
	if ey0 > ey1 {
		return
	}
	minXf, maxXf := float64(drawClip.Min.X), float64(drawClip.Max.X)
	w := drawClip.Dx()
	maxFX := int64(w) << aaShift
	var fx0, fx1 int64
	if rect.Min.X <= minXf {
		fx0 = 0
	} else if rect.Min.X >= maxXf {
		return
	} else {
		fx0 = fastRoundInt64((rect.Min.X - minXf) * aaScale)
	}
	if rect.Max.X >= maxXf {
		fx1 = maxFX
	} else if rect.Max.X <= minXf {
		return
	} else {
		fx1 = fastRoundInt64((rect.Max.X - minXf) * aaScale)
	}
	if fx0 < 0 {
		fx0 = 0
	}
	if fx1 > maxFX {
		fx1 = maxFX
	}
	if fx0 >= fx1 {
		return
	}
	ex0 := int(fx0 >> aaShift)
	rx0 := int32(fx0 & aaMask)
	ex1 := int((fx1 - 1) >> aaShift)
	rx1 := int32(fx1 - (int64(ex1) << aaShift))
	tw := tileRect.Dx()
	minX := drawClip.Min.X
	minY := drawClip.Min.Y
	emitSpan := func(row []byte, y, x0, x1 int, cov uint8) {
		blendSolidClippedSpanRGBA8(row, px, blend, origin, tileRect, tw, clipMask, y, x0, x1, cov)
	}
	if ex0 == ex1 {
		wCov := rx1 - rx0
		pxX := minX + ex0
		for row := ey0; row <= ey1; row++ {
			yStart := max(fy0, int64(row)<<aaShift)
			yEnd := min(fy1, int64(row+1)<<aaShift)
			c := rectCoverage256(int32(yEnd-yStart), wCov)
			if c > 0 {
				y := minY + row
				emitSpan(target.Data[(y-origin.Y)*target.Stride:], y, pxX, pxX+1, c)
			}
		}
		return
	}
	midStart := ex0
	if rx0 > 0 {
		midStart = ex0 + 1
	}
	midEnd := ex1 + 1
	if rx1 < aaScale {
		midEnd = ex1
	}
	leftX := minX + ex0
	rightX := minX + ex1
	midX0 := minX + midStart
	midX1 := minX + midEnd
	for row := ey0; row <= ey1; row++ {
		yStart := max(fy0, int64(row)<<aaShift)
		yEnd := min(fy1, int64(row+1)<<aaShift)
		hCov := int32(yEnd - yStart)
		y := minY + row
		dRow := target.Data[(y-origin.Y)*target.Stride:]
		if rx0 > 0 {
			if c := rectCoverage256(hCov, aaScale-rx0); c > 0 {
				emitSpan(dRow, y, leftX, leftX+1, c)
			}
		}
		if midStart < midEnd {
			if c := rectCoverage256(hCov, aaScale); c > 0 {
				emitSpan(dRow, y, midX0, midX1, c)
			}
		}
		if rx1 < aaScale {
			if c := rectCoverage256(hCov, rx1); c > 0 {
				emitSpan(dRow, y, rightX, rightX+1, c)
			}
		}
	}
}

// fillRasterSpans 将光栅器产出的覆盖率Span按着色器类型高速合成到目标表面
// 入参: ras 解析光栅器, cmd 编译后的填充热头, arena 冷数据仓库, target 目标表面, origin 目标表面像素原点, tileRect 瓦片矩形, clipMask 瓦片裁剪掩码, ks 可选挖空状态, ng 可选非隔离透明组, tr 可选形状跟踪器, opts 渲染选项
func fillRasterSpans(ras *analyticRasterizer, cmd *compiledOp, arena *compiledOpArena, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte, ks *knockoutState, ng *nonIsolatedGroup, tr *shapeTracker, opts RenderOptions) {
	tw := tileRect.Dx()
	blend := cmd.blend
	trackAlpha := ng != nil && len(ng.alpha) > 0
	if ks == nil && tr == nil && !trackAlpha && cmd.paintIdx < 0 && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() {
		col := cmd.solidColor
		if opts.HDRPeakNits > 0 {
			col = ToneMapHDR(col, opts.HDRPeakNits)
		}
		px := col.ToRGBA8()
		if px.A == 0 && blend == BlendNormal {
			return
		}
		ras.sweepSolidRGBA8(cmd.rule, target, origin, tileRect, clipMask, px, blend)
		return
	}
	if cmd.paintIdx >= 0 {
		pd := &arena.paints[cmd.paintIdx]
		if ks == nil && tr == nil && !trackAlpha && pd.gradLUT != nil && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() {
			if cmd.flags&opFlagHasPaintInv != 0 {
				fillGradientSpansRGBA8(ras, cmd.rule, pd.paint.Kind, pd.paint.Gradient, pd.paintInv, pd.gradLUT, pd.gradBgPx, cmd.flags&opFlagGradHasBg != 0, cmd.flags&opFlagGradOpaque != 0, blend, target, origin, tileRect, clipMask)
			}
			return
		}
		if ks == nil && tr == nil && !trackAlpha && pd.paint.Kind == PaintMesh && pd.mesh != nil && cmd.flags&opFlagHasPaintInv != 0 && pd.paintInv.IsAffine() && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() && opts.HDRPeakNits <= 0 {
			fillMeshSpansRGBA8(ras, cmd.rule, pd.mesh, pd.paintInv, blend, target, origin, tileRect, clipMask)
			return
		}
		if ks == nil && tr == nil && !trackAlpha && cmd.flags&opFlagHasPaintInv != 0 && pd.paintInv.IsAffine() && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() && opts.HDRPeakNits <= 0 {
			if pd.paint.Kind == PaintPattern && pd.patternSurf != nil && pd.paint.Pattern != nil && fillPatternSpansRGBA8(ras, cmd.rule, pd.patternSurf, pd.patternTile, pd.paint.Pattern, pd.paintInv, blend, target, origin, tileRect, clipMask) {
				return
			}
			if pd.paint.Kind == PaintImage && pd.paint.Image != nil && pd.paint.Image.Surface != nil && !pd.paint.Image.AlphaMask && fillImagePaintSpansRGBA8(ras, cmd.rule, pd.paint.Image, pd.paintInv, blend, target, origin, tileRect, clipMask) {
				return
			}
		}
	}
	toneMap := opts.HDRPeakNits > 0 && target.Format != PixelRGBA32FPremul
	pe := initPaintSpanEval(cmd, arena, toneMap, opts.HDRPeakNits)
	if !pe.valid && ks == nil && tr == nil && blend == BlendNormal {
		return
	}
	const inv255 = float32(1.0 / 255.0)
	ras.sweepBatch(cmd.rule, func(spans []aaSpan) {
		for _, sp := range spans {
			y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
			dy := y - origin.Y
			mRow := (y - tileRect.Min.Y) * tw
			row := pe.beginRow(y, x0)
			for x := x0; x < x1; x++ {
				curX, curY, curTX, curTY := row.advance()
				c := cov
				if clipMask != nil {
					mc := clipMask[mRow+(x-tileRect.Min.X)]
					if mc == 0 {
						continue
					}
					c = uint8(div255(uint32(cov) * uint32(mc)))
					if c == 0 {
						continue
					}
				}
				pm, srcSpace, ok := pe.evalPremul(x, y, curX, curY, curTX, curTY)
				if ks != nil {
					if !ok {
						pm = Transparent
					}
					writeKnockoutPremulPixel(ks, target, x-origin.X, dy, pm, srcSpace, float32(c)*inv255, blend)
					continue
				}
				if tr != nil {
					tr.record(x, y, float32(c)*inv255)
				}
				if !ok || (pm.A <= 0 && blend == BlendNormal) {
					continue
				}
				if trackAlpha && pm.A > 0 {
					ng.recordAlpha(x, y, pm.A*float32(c)*inv255)
				}
				writeBlendedPremulPixelInSpace(target, x-origin.X, dy, pm, srcSpace, c, blend)
			}
		}
	})
}

// fillMeshSpansRGBA8 使用预乘直步进、连续段线性差分与SIMD写出沿扫描线X步进高速渲染sRGB RGBA8网格渐变
// 入参: ras 解析光栅器, rule 填充规则, mesh 预编译网格BVH, paintInv 局部仿射逆矩阵, blend 混合模式, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipMask 可选裁剪掩码
func fillMeshSpansRGBA8(ras *analyticRasterizer, rule FillRule, mesh *meshBVH, paintInv Matrix, blend BlendMode, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte) {
	tw := tileRect.Dx()
	m0, m1, m2, m3, m4, m5 := paintInv[0], paintInv[1], paintInv[2], paintInv[3], paintInv[4], paintInv[5]
	normalBlend := blend == BlendNormal
	var meshTmp [tileSize * 4]byte
	ras.sweepBatch(rule, func(spans []aaSpan) {
		for _, sp := range spans {
			y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
			dy := y - origin.Y
			row := target.Data[dy*target.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			py := float64(y) + 0.5
			px0 := float64(x0) + 0.5
			lx := m0*px0 + m1*py + m2
			ly := m3*px0 + m4*py + m5
			cur := newMeshSpanCursor(mesh, m0, m3)
			if normalBlend && clipMask == nil {
				count := x1 - x0
				off := (x0 - origin.X) * 4
				i := 0
				for i < count {
					if cur.active && count-i >= 2 {
						run, r0, g0, b0, a0, dr, dg, db, da, opaque := cur.activeLinearRun(count - i)
						if run > 0 {
							if opaque && cov == 255 {
								simdFillLinearColorSpanRGBA8(row[off:off+run*4], r0, g0, b0, a0, dr, dg, db, da, run)
							} else {
								for done := 0; done < run; done += tileSize {
									chunk := min(tileSize, run-done)
									fd := float32(done)
									simdFillLinearColorSpanRGBA8(meshTmp[:chunk*4], r0+fd*dr, g0+fd*dg, b0+fd*db, a0+fd*da, dr, dg, db, da, chunk)
									simdBlendPremulRow(row[off+done*4:], meshTmp[:chunk*4], chunk, uint32(cov))
								}
							}
							lx += float64(run) * m0
							ly += float64(run) * m3
							off += run * 4
							i += run
							continue
						}
					}
					px, ok := cur.stepPremulRGBA8(lx, ly)
					lx += m0
					ly += m3
					if ok {
						a := uint8(px >> 24)
						if a == 255 && cov == 255 {
							binary.LittleEndian.PutUint32(row[off:], px)
						} else if a > 0 {
							blendPixelRGBA8(row[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, cov, BlendNormal)
						}
					}
					off += 4
					i++
				}
				continue
			}
			for x := x0; x < x1; x++ {
				cx, cy := lx, ly
				lx += m0
				ly += m3
				c := cov
				if clipMask != nil {
					mc := clipMask[mRow+(x-tileRect.Min.X)]
					if mc == 0 {
						cur.active = false
						continue
					}
					c = uint8(div255(uint32(cov) * uint32(mc)))
					if c == 0 {
						cur.active = false
						continue
					}
				}
				px, ok := cur.stepPremulRGBA8(cx, cy)
				if !ok {
					continue
				}
				a := uint8(px >> 24)
				if a == 0 && normalBlend {
					continue
				}
				off := (x - origin.X) * 4
				if normalBlend && c == 255 && a == 255 {
					binary.LittleEndian.PutUint32(row[off:], px)
				} else {
					blendPixelRGBA8(row[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, c, blend)
				}
			}
		}
	})
}

// wrapPosMod 将实数v规约至半开周期区间[0,period)
// 入参: v 原始坐标, period 正周期长度
// 返回: float64 规约后坐标
func wrapPosMod(v, period float64) float64 {
	r := math.Mod(v, period)
	if r < 0 {
		r += period
		if r >= period {
			return 0
		}
	}
	return r
}

// mapCoord1DSpread 按指定延展模式将整数坐标映射至有效范围[0,size-1]
// 入参: i 整数坐标, size 轴长度, spread 延展模式
// 返回: int 映射索引, bool 是否有效
func mapCoord1DSpread(i, size int, spread SpreadMode) (int, bool) {
	switch spread {
	case SpreadNone:
		if i < 0 || i >= size {
			return 0, false
		}
		return i, true
	case SpreadRepeat:
		r := i % size
		if r < 0 {
			r += size
		}
		return r, true
	case SpreadReflect:
		if size <= 1 {
			return 0, true
		}
		p := size * 2
		r := i % p
		if r < 0 {
			r += p
		}
		if r >= size {
			r = p - 1 - r
		}
		return r, true
	default:
		if i < 0 {
			return 0, true
		}
		if i >= size {
			return size - 1, true
		}
		return i, true
	}
}

// sampleRGBA8BilinearSpreadPx 按指定延展模式在浮点源坐标(u,v)处执行精确双线性RGBA8采样
// 入参: s RGBA8预乘源表面, u 源X坐标, v 源Y坐标, spread 延展模式
// 返回: uint32 打包预乘RGBA8像素
func sampleRGBA8BilinearSpreadPx(s *Surface, u, v float64, spread SpreadMode) uint32 {
	w, h := s.Width, s.Height
	if spread == SpreadNone && (u < 0 || v < 0 || u >= float64(w) || v >= float64(h)) {
		return 0
	}
	fx, fy := u-0.5, v-0.5
	x0 := int(math.Floor(fx))
	y0 := int(math.Floor(fy))
	tx := float32(fx - float64(x0))
	ty := float32(fy - float64(y0))
	ix0, okX0 := mapCoord1DSpread(x0, w, spread)
	ix1, okX1 := mapCoord1DSpread(x0+1, w, spread)
	iy0, okY0 := mapCoord1DSpread(y0, h, spread)
	iy1, okY1 := mapCoord1DSpread(y0+1, h, spread)
	ux, uy := 1-tx, 1-ty
	w00, w10, w01, w11 := ux*uy, tx*uy, ux*ty, tx*ty
	var r, g, b, a float32
	if okY0 {
		row0 := s.Data[iy0*s.Stride:]
		if okX0 {
			o := ix0 * 4
			r += float32(row0[o]) * w00
			g += float32(row0[o+1]) * w00
			b += float32(row0[o+2]) * w00
			a += float32(row0[o+3]) * w00
		}
		if okX1 {
			o := ix1 * 4
			r += float32(row0[o]) * w10
			g += float32(row0[o+1]) * w10
			b += float32(row0[o+2]) * w10
			a += float32(row0[o+3]) * w10
		}
	}
	if okY1 {
		row1 := s.Data[iy1*s.Stride:]
		if okX0 {
			o := ix0 * 4
			r += float32(row1[o]) * w01
			g += float32(row1[o+1]) * w01
			b += float32(row1[o+2]) * w01
			a += float32(row1[o+3]) * w01
		}
		if okX1 {
			o := ix1 * 4
			r += float32(row1[o]) * w11
			g += float32(row1[o+1]) * w11
			b += float32(row1[o+2]) * w11
			a += float32(row1[o+3]) * w11
		}
	}
	r8, g8, b8, a8 := clampByte32(r), clampByte32(g), clampByte32(b), clampByte32(a)
	if s.Opaque && spread != SpreadNone {
		a8 = 255
	}
	return uint32(r8) | uint32(g8)<<8 | uint32(b8)<<16 | uint32(a8)<<24
}

// blitRGBA8RowNormalClipped 将连续RGBA8源切片按Normal模式与可选裁剪掩码高速合成至目标行
// 入参: dst 目标起始切片, src 源起始切片, mask 可选裁剪掩码切片(与count等长或为nil), count 像素数, cov 覆盖率, srcOpaque 源是否全不透明
func blitRGBA8RowNormalClipped(dst, src, mask []byte, count int, cov uint32, srcOpaque bool) {
	if count <= 0 || cov == 0 {
		return
	}
	if mask == nil {
		if srcOpaque && cov == 255 {
			copy(dst[:count*4], src[:count*4])
		} else {
			simdBlendPremulRow(dst, src, count, cov)
		}
		return
	}
	i := 0
	for i < count {
		for i+8 <= count && binary.LittleEndian.Uint64(mask[i:]) == 0 {
			i += 8
		}
		for i < count && mask[i] == 0 {
			i++
		}
		if i >= count {
			break
		}
		if mask[i] == 255 {
			runStart := i
			i++
			for i+8 <= count && binary.LittleEndian.Uint64(mask[i:]) == ^uint64(0) {
				i += 8
			}
			for i < count && mask[i] == 255 {
				i++
			}
			runLen := i - runStart
			off := runStart * 4
			if srcOpaque && cov == 255 {
				copy(dst[off:off+runLen*4], src[off:off+runLen*4])
			} else {
				simdBlendPremulRow(dst[off:], src[off:], runLen, cov)
			}
			continue
		}
		c := uint8(div255(cov * uint32(mask[i])))
		if c != 0 {
			off := i * 4
			a := src[off+3]
			if a != 0 {
				blendPixelRGBA8(dst[off:], src[off], src[off+1], src[off+2], a, c, BlendNormal)
			}
		}
		i++
	}
}

// affineBilinearSafeRun 计算双线性采样坐标在源表面安全内区[0,w-1)x[0,h-1)内满足16.16定点无越界的最大连续像素数
// 入参: fx/fy 当前像素中心坐标(u-0.5,v-0.5), du/dv X步进, w/h 源宽高, maxRun 最大允许步数
// 返回: int 安全连续像素数, int64 初始uFix, int64 初始vFix, int64 步进duFix, int64 步进dvFix
func affineBilinearSafeRun(fx, fy, du, dv float64, w, h, maxRun int) (int, int64, int64, int64, int64) {
	maxFx := float64(w - 1)
	maxFy := float64(h - 1)
	if fx < 0 || fx >= maxFx || fy < 0 || fy >= maxFy || math.Abs(du) >= 16384 || math.Abs(dv) >= 16384 {
		return 0, 0, 0, 0, 0
	}
	remX := maxRun
	if du > 1e-12 {
		remX = int((maxFx-fx)/du) + 1
	} else if du < -1e-12 {
		remX = int(fx/(-du)) + 1
	}
	remY := maxRun
	if dv > 1e-12 {
		remY = int((maxFy-fy)/dv) + 1
	} else if dv < -1e-12 {
		remY = int(fy/(-dv)) + 1
	}
	run := min(maxRun, min(remX, remY))
	if run <= 0 {
		return 0, 0, 0, 0, 0
	}
	uFix := fastRoundInt64(fx * 65536)
	vFix := fastRoundInt64(fy * 65536)
	duFix := fastRoundInt64(du * 65536)
	dvFix := fastRoundInt64(dv * 65536)
	maxUFix := int64(w-1) << 16
	maxVFix := int64(h-1) << 16
	if uFix < 0 || uFix >= maxUFix || vFix < 0 || vFix >= maxVFix {
		return 0, 0, 0, 0, 0
	}
	for run > 0 {
		eu := uFix + int64(run-1)*duFix
		ev := vFix + int64(run-1)*dvFix
		if eu >= 0 && eu < maxUFix && ev >= 0 && ev < maxVFix {
			break
		}
		run--
	}
	return run, uFix, vFix, duFix, dvFix
}

// fillPatternSpansRGBA8 为sRGB RGBA8平铺底纹提供轴对齐周期切片与仿射双线性安全分段SIMD快速渲染通路
// 入参: ras 解析光栅器, rule 填充规则, patSurf 预光栅化底纹表面, tile 底纹逻辑矩形, pat 底纹规格, paintInv 仿射逆矩阵, blend 混合模式, target 目标RGBA8表面, origin 目标原点, tileRect 瓦片矩形, clipMask 可选裁剪掩码
// 返回: bool 是否已由快速通路完成渲染
func fillPatternSpansRGBA8(ras *analyticRasterizer, rule FillRule, patSurf *Surface, tile Rect, pat *PatternSpec, paintInv Matrix, blend BlendMode, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte) bool {
	if blend != BlendNormal || patSurf.Format != PixelRGBA8Premul || !patSurf.Space.IsSRGB() || patSurf.Width <= 0 || patSurf.Height <= 0 {
		return false
	}
	xStep := pat.XStep
	if xStep <= DefaultEpsilon {
		xStep = tile.Width()
	}
	yStep := pat.YStep
	if yStep <= DefaultEpsilon {
		yStep = tile.Height()
	}
	if xStep <= DefaultEpsilon || yStep <= DefaultEpsilon || tile.Width() <= DefaultEpsilon || tile.Height() <= DefaultEpsilon {
		return false
	}
	if math.Abs(xStep-tile.Width()) > DefaultEpsilon || math.Abs(yStep-tile.Height()) > DefaultEpsilon {
		return false
	}
	m0, m1, m2, m3, m4, m5 := paintInv[0], paintInv[1], paintInv[2], paintInv[3], paintInv[4], paintInv[5]
	patW, patH := patSurf.Width, patSurf.Height
	patUScale := float64(patW) / tile.Width()
	patVScale := float64(patH) / tile.Height()
	scaleX := math.Hypot(m0, m3) * patUScale
	scaleY := math.Hypot(m1, m4) * patVScale
	filter := pat.Filter
	if filter == FilterAuto {
		if scaleX > 1.0+1e-6 || scaleY > 1.0+1e-6 {
			return false
		}
		filter = FilterBilinear
	}
	if filter != FilterBilinear && filter != FilterNearest {
		return false
	}
	tw := tileRect.Dx()
	if math.Abs(m1) <= 1e-9 && math.Abs(m3) <= 1e-9 && math.Abs(m0*patUScale-1) <= 1e-9 && math.Abs(m4*patVScale-1) <= 1e-9 {
		u0 := (m0*(float64(tileRect.Min.X)+0.5)+m2-tile.Min.X)*patUScale - 0.5
		v0 := (m4*(float64(tileRect.Min.Y)+0.5)+m5-tile.Min.Y)*patVScale - 0.5
		offX := int(math.Round(u0)) - tileRect.Min.X
		offY := int(math.Round(v0)) - tileRect.Min.Y
		uLast := (m0*(float64(tileRect.Max.X-1)+0.5)+m2-tile.Min.X)*patUScale - 0.5
		vLast := (m4*(float64(tileRect.Max.Y-1)+0.5)+m5-tile.Min.Y)*patVScale - 0.5
		if math.Abs(u0-float64(tileRect.Min.X+offX)) <= 1e-6 && math.Abs(v0-float64(tileRect.Min.Y+offY)) <= 1e-6 &&
			math.Abs(uLast-float64(tileRect.Max.X-1+offX)) <= 1e-5 && math.Abs(vLast-float64(tileRect.Max.Y-1+offY)) <= 1e-5 {
			ras.sweepBatch(rule, func(spans []aaSpan) {
				for _, sp := range spans {
					y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
					sy := (y + offY) % patH
					if sy < 0 {
						sy += patH
					}
					srcRow := patSurf.Data[sy*patSurf.Stride:]
					dstRow := target.Data[(y-origin.Y)*target.Stride:]
					mRow := (y - tileRect.Min.Y) * tw
					sx := (x0 + offX) % patW
					if sx < 0 {
						sx += patW
					}
					rem := x1 - x0
					dx := x0
					for rem > 0 {
						seg := min(rem, patW-sx)
						var segMask []byte
						if clipMask != nil {
							mo := mRow + (dx - tileRect.Min.X)
							segMask = clipMask[mo : mo+seg]
						}
						blitRGBA8RowNormalClipped(dstRow[(dx-origin.X)*4:], srcRow[sx*4:], segMask, seg, uint32(cov), patSurf.Opaque)
						dx += seg
						rem -= seg
						sx = 0
					}
				}
			})
			return true
		}
	}
	if filter != FilterBilinear || patW < 2 || patH < 2 {
		return false
	}
	wf, hf := float64(patW), float64(patH)
	du := m0 * patUScale
	dv := m3 * patVScale
	var patTmp [tileSize * 4]byte
	ras.sweepBatch(rule, func(spans []aaSpan) {
		for _, sp := range spans {
			y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
			dstRow := target.Data[(y-origin.Y)*target.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			py := float64(y) + 0.5
			px0 := float64(x0) + 0.5
			u := wrapPosMod((m0*px0+m1*py+m2-tile.Min.X)*patUScale, wf)
			v := wrapPosMod((m3*px0+m4*py+m5-tile.Min.Y)*patVScale, hf)
			rem := x1 - x0
			dx := x0
			for rem > 0 {
				run, uFix, vFix, duFix, dvFix := affineBilinearSafeRun(u-0.5, v-0.5, du, dv, patW, patH, rem)
				if run >= 4 {
					if clipMask == nil && patSurf.Opaque && cov == 255 {
						simdSampleAffineBilinearRGBA8(dstRow[(dx-origin.X)*4:], patSurf.Data, patSurf.Stride, uFix, vFix, duFix, dvFix, run, true)
					} else {
						curU, curV := uFix, vFix
						for done := 0; done < run; done += tileSize {
							chunk := min(tileSize, run-done)
							simdSampleAffineBilinearRGBA8(patTmp[:chunk*4], patSurf.Data, patSurf.Stride, curU, curV, duFix, dvFix, chunk, patSurf.Opaque)
							var segMask []byte
							if clipMask != nil {
								mo := mRow + (dx + done - tileRect.Min.X)
								segMask = clipMask[mo : mo+chunk]
							}
							blitRGBA8RowNormalClipped(dstRow[(dx+done-origin.X)*4:], patTmp[:chunk*4], segMask, chunk, uint32(cov), patSurf.Opaque)
							curU += int64(chunk) * duFix
							curV += int64(chunk) * dvFix
						}
					}
					u = wrapPosMod(u+float64(run)*du, wf)
					v = wrapPosMod(v+float64(run)*dv, hf)
					dx += run
					rem -= run
					continue
				}
				c := cov
				if clipMask != nil {
					mc := clipMask[mRow+(dx-tileRect.Min.X)]
					if mc == 0 {
						u = wrapPosMod(u+du, wf)
						v = wrapPosMod(v+dv, hf)
						dx++
						rem--
						continue
					}
					c = uint8(div255(uint32(cov) * uint32(mc)))
				}
				if c != 0 {
					px := sampleRGBA8BilinearSpreadPx(patSurf, u, v, SpreadRepeat)
					a := uint8(px >> 24)
					if a != 0 {
						off := (dx - origin.X) * 4
						if c == 255 && a == 255 {
							binary.LittleEndian.PutUint32(dstRow[off:], px)
						} else {
							blendPixelRGBA8(dstRow[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, c, BlendNormal)
						}
					}
				}
				u = wrapPosMod(u+du, wf)
				v = wrapPosMod(v+dv, hf)
				dx++
				rem--
			}
		}
	})
	return true
}

// fillImagePaintSpansRGBA8 为路径PaintImage sRGB RGBA8着色器提供轴对齐切片与仿射双线性安全分段SIMD快速渲染通路
// 入参: ras 解析光栅器, rule 填充规则, img 图像着色器规格, paintInv 仿射逆矩阵, blend 混合模式, target 目标RGBA8表面, origin 目标原点, tileRect 瓦片矩形, clipMask 可选裁剪掩码
// 返回: bool 是否已由快速通路完成渲染
func fillImagePaintSpansRGBA8(ras *analyticRasterizer, rule FillRule, img *ImagePaintSpec, paintInv Matrix, blend BlendMode, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte) bool {
	s := img.Surface
	if blend != BlendNormal || s.Format != PixelRGBA8Premul || !s.Space.IsSRGB() || s.Width <= 0 || s.Height <= 0 || img.Opacity < 0 || img.Opacity > 1 {
		return false
	}
	if img.Opacity == 0 {
		return true
	}
	m0, m1, m2, m3, m4, m5 := paintInv[0], paintInv[1], paintInv[2], paintInv[3], paintInv[4], paintInv[5]
	scaleX := math.Hypot(m0, m3)
	scaleY := math.Hypot(m1, m4)
	filter := img.Filter
	if filter == FilterAuto {
		if scaleX > 1.0+1e-6 || scaleY > 1.0+1e-6 {
			return false
		}
		filter = FilterBilinear
	}
	if filter != FilterBilinear && filter != FilterNearest {
		return false
	}
	w, h := s.Width, s.Height
	tw := tileRect.Dx()
	opacity := float64(img.Opacity)
	fullOpaque := img.Opacity >= 1
	if math.Abs(m1) <= 1e-9 && math.Abs(m3) <= 1e-9 && math.Abs(m0-1) <= 1e-9 && math.Abs(m4-1) <= 1e-9 {
		u0 := m0*(float64(tileRect.Min.X)+0.5) + m2 - 0.5
		v0 := m4*(float64(tileRect.Min.Y)+0.5) + m5 - 0.5
		offX := int(math.Round(u0)) - tileRect.Min.X
		offY := int(math.Round(v0)) - tileRect.Min.Y
		uLast := m0*(float64(tileRect.Max.X-1)+0.5) + m2 - 0.5
		vLast := m4*(float64(tileRect.Max.Y-1)+0.5) + m5 - 0.5
		if math.Abs(u0-float64(tileRect.Min.X+offX)) <= 1e-6 && math.Abs(v0-float64(tileRect.Min.Y+offY)) <= 1e-6 &&
			math.Abs(uLast-float64(tileRect.Max.X-1+offX)) <= 1e-5 && math.Abs(vLast-float64(tileRect.Max.Y-1+offY)) <= 1e-5 {
			ras.sweepBatch(rule, func(spans []aaSpan) {
				for _, sp := range spans {
					y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
					effCov := uint32(cov)
					if !fullOpaque {
						effCov = uint32(fastRoundInt64(float64(cov) * opacity))
						if effCov == 0 {
							continue
						}
					}
					sy, okY := mapCoord1DSpread(y+offY, h, img.Spread)
					if !okY {
						continue
					}
					srcRow := s.Data[sy*s.Stride:]
					dstRow := target.Data[(y-origin.Y)*target.Stride:]
					mRow := (y - tileRect.Min.Y) * tw
					switch img.Spread {
					case SpreadNone:
						vx0 := max(x0, -offX)
						vx1 := min(x1, w-offX)
						if vx0 >= vx1 {
							continue
						}
						seg := vx1 - vx0
						var segMask []byte
						if clipMask != nil {
							mo := mRow + (vx0 - tileRect.Min.X)
							segMask = clipMask[mo : mo+seg]
						}
						blitRGBA8RowNormalClipped(dstRow[(vx0-origin.X)*4:], srcRow[(vx0+offX)*4:], segMask, seg, effCov, s.Opaque)
					case SpreadPad:
						leftEnd := min(x1, -offX)
						if leftEnd > x0 {
							lpx := color.RGBA{R: srcRow[0], G: srcRow[1], B: srcRow[2], A: srcRow[3]}
							blendSolidClippedSpanRGBA8(dstRow, lpx, BlendNormal, origin, tileRect, tw, clipMask, y, x0, leftEnd, uint8(effCov))
						}
						vx0 := max(x0, -offX)
						vx1 := min(x1, w-offX)
						if vx0 < vx1 {
							seg := vx1 - vx0
							var segMask []byte
							if clipMask != nil {
								mo := mRow + (vx0 - tileRect.Min.X)
								segMask = clipMask[mo : mo+seg]
							}
							blitRGBA8RowNormalClipped(dstRow[(vx0-origin.X)*4:], srcRow[(vx0+offX)*4:], segMask, seg, effCov, s.Opaque)
						}
						rightStart := max(x0, w-offX)
						if rightStart < x1 {
							ro := (w - 1) * 4
							rpx := color.RGBA{R: srcRow[ro], G: srcRow[ro+1], B: srcRow[ro+2], A: srcRow[ro+3]}
							blendSolidClippedSpanRGBA8(dstRow, rpx, BlendNormal, origin, tileRect, tw, clipMask, y, rightStart, x1, uint8(effCov))
						}
					case SpreadRepeat:
						sx := (x0 + offX) % w
						if sx < 0 {
							sx += w
						}
						rem := x1 - x0
						dx := x0
						for rem > 0 {
							seg := min(rem, w-sx)
							var segMask []byte
							if clipMask != nil {
								mo := mRow + (dx - tileRect.Min.X)
								segMask = clipMask[mo : mo+seg]
							}
							blitRGBA8RowNormalClipped(dstRow[(dx-origin.X)*4:], srcRow[sx*4:], segMask, seg, effCov, s.Opaque)
							dx += seg
							rem -= seg
							sx = 0
						}
					default:
						for x := x0; x < x1; x++ {
							c := uint8(effCov)
							if clipMask != nil {
								mc := clipMask[mRow+(x-tileRect.Min.X)]
								if mc == 0 {
									continue
								}
								c = uint8(div255(effCov * uint32(mc)))
								if c == 0 {
									continue
								}
							}
							sx, _ := mapCoord1DSpread(x+offX, w, img.Spread)
							so := sx * 4
							a := srcRow[so+3]
							if a == 0 {
								continue
							}
							do := (x - origin.X) * 4
							if c == 255 && a == 255 {
								copy(dstRow[do:do+4], srcRow[so:so+4])
							} else {
								blendPixelRGBA8(dstRow[do:], srcRow[so], srcRow[so+1], srcRow[so+2], a, c, BlendNormal)
							}
						}
					}
				}
			})
			return true
		}
	}
	if filter != FilterBilinear || w < 2 || h < 2 {
		return false
	}
	var imgTmp [tileSize * 4]byte
	ras.sweepBatch(rule, func(spans []aaSpan) {
		for _, sp := range spans {
			y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
			effCov := uint32(cov)
			if !fullOpaque {
				effCov = uint32(fastRoundInt64(float64(cov) * opacity))
				if effCov == 0 {
					continue
				}
			}
			dstRow := target.Data[(y-origin.Y)*target.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			py := float64(y) + 0.5
			px0 := float64(x0) + 0.5
			u := m0*px0 + m1*py + m2
			v := m3*px0 + m4*py + m5
			rem := x1 - x0
			dx := x0
			for rem > 0 {
				run, uFix, vFix, duFix, dvFix := affineBilinearSafeRun(u-0.5, v-0.5, m0, m3, w, h, rem)
				if run >= 4 {
					if clipMask == nil && s.Opaque && effCov == 255 {
						simdSampleAffineBilinearRGBA8(dstRow[(dx-origin.X)*4:], s.Data, s.Stride, uFix, vFix, duFix, dvFix, run, true)
					} else {
						curU, curV := uFix, vFix
						for done := 0; done < run; done += tileSize {
							chunk := min(tileSize, run-done)
							simdSampleAffineBilinearRGBA8(imgTmp[:chunk*4], s.Data, s.Stride, curU, curV, duFix, dvFix, chunk, s.Opaque)
							var segMask []byte
							if clipMask != nil {
								mo := mRow + (dx + done - tileRect.Min.X)
								segMask = clipMask[mo : mo+chunk]
							}
							blitRGBA8RowNormalClipped(dstRow[(dx+done-origin.X)*4:], imgTmp[:chunk*4], segMask, chunk, effCov, s.Opaque)
							curU += int64(chunk) * duFix
							curV += int64(chunk) * dvFix
						}
					}
					u += float64(run) * m0
					v += float64(run) * m3
					dx += run
					rem -= run
					continue
				}
				c := uint8(effCov)
				if clipMask != nil {
					mc := clipMask[mRow+(dx-tileRect.Min.X)]
					if mc == 0 {
						u += m0
						v += m3
						dx++
						rem--
						continue
					}
					c = uint8(div255(effCov * uint32(mc)))
				}
				if c != 0 {
					px := sampleRGBA8BilinearSpreadPx(s, u, v, img.Spread)
					a := uint8(px >> 24)
					if a != 0 {
						off := (dx - origin.X) * 4
						if c == 255 && a == 255 {
							binary.LittleEndian.PutUint32(dstRow[off:], px)
						} else {
							blendPixelRGBA8(dstRow[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, c, BlendNormal)
						}
					}
				}
				u += m0
				v += m3
				dx++
				rem--
			}
		}
	})
	return true
}

// preparePaintMatrix 预计算着色器局部逆矩阵
// 入参: paint 着色器, mat 图元设备矩阵
// 返回: Matrix 逆矩阵, bool 是否可逆
func preparePaintMatrix(paint Paint, mat Matrix) (Matrix, bool) {
	switch paint.Kind {
	case PaintLinear, PaintRadial, PaintSweep:
		if paint.Gradient != nil {
			return mat.Mul(normalizeMatrix(paint.Gradient.Matrix)).Invert()
		}
	case PaintMesh:
		if paint.Mesh != nil {
			return mat.Mul(normalizeMatrix(paint.Mesh.Matrix)).Invert()
		}
	case PaintImage:
		if paint.Image != nil {
			return mat.Mul(normalizeMatrix(paint.Image.Matrix)).Invert()
		}
	case PaintPattern:
		if paint.Pattern != nil {
			return mat.Mul(normalizeMatrix(paint.Pattern.Matrix)).Invert()
		}
	case PaintShader:
		if paint.Shader != nil {
			return mat.Mul(normalizeMatrix(paint.Shader.Matrix)).Invert()
		}
	}
	return Matrix{}, false
}

// hashGradientLUTSpec 计算决定1024级渐变查找表内容的色标、插值与背景色64位哈希值
// 入参: g 渐变规格指针
// 返回: uint64 64位FNV-1a哈希值
func hashGradientLUTSpec(g *GradientSpec) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	h := uint64(offset64)
	h = (h ^ uint64(g.Interp)) * prime64
	h = (h ^ uint64(len(g.Stops))) * prime64
	if g.Background != nil {
		bg := *g.Background
		h = (h ^ 1) * prime64
		h = (h ^ uint64(math.Float32bits(bg.R))) * prime64
		h = (h ^ uint64(math.Float32bits(bg.G))) * prime64
		h = (h ^ uint64(math.Float32bits(bg.B))) * prime64
		h = (h ^ uint64(math.Float32bits(bg.A))) * prime64
	}
	for _, stop := range g.Stops {
		h = (h ^ math.Float64bits(stop.Offset)) * prime64
		h = (h ^ uint64(math.Float32bits(stop.Color.R))) * prime64
		h = (h ^ uint64(math.Float32bits(stop.Color.G))) * prime64
		h = (h ^ uint64(math.Float32bits(stop.Color.B))) * prime64
		h = (h ^ uint64(math.Float32bits(stop.Color.A))) * prime64
	}
	return h
}

// equalGradientLUTSpec 精确判定两份无自定义Sample回调的渐变规格是否生成完全相同的1024级查找表
// 入参: a/b 渐变规格指针
// 返回: bool 查找表是否逐项等价
func equalGradientLUTSpec(a, b *GradientSpec) bool {
	if a.Sample != nil || b.Sample != nil || a.Interp != b.Interp || len(a.Stops) != len(b.Stops) {
		return false
	}
	if (a.Background == nil) != (b.Background == nil) {
		return false
	}
	if a.Background != nil && *a.Background != *b.Background {
		return false
	}
	for i := range a.Stops {
		if a.Stops[i] != b.Stops[i] {
			return false
		}
	}
	return true
}

// compileGradientLUT 在帧编译阶段按指针与同参色标去重并复用帧级Arena缓冲构建1024级预乘RGBA8查找表
// 入参: st 帧级场景编译上下文, paint 着色器
// 返回: *[1024]uint32 打包查找表, uint32 打包背景像素, bool 是否含可见背景, bool 查找表是否全不透明
func compileGradientLUT(st *sceneCompileState, paint Paint) (*[1024]uint32, uint32, bool, bool) {
	if !st.fastGrad || (paint.Kind != PaintLinear && paint.Kind != PaintRadial && paint.Kind != PaintSweep) || paint.Gradient == nil || (paint.Gradient.Sample != nil && paint.Gradient.ExactSample) {
		return nil, 0, false, false
	}
	g := paint.Gradient
	if st.gradByPtr != nil {
		if idx, ok := st.gradByPtr[g]; ok {
			e := &st.gradEntries[idx]
			return e.lut, e.bgPx, e.hasBg, e.opaque
		}
	}
	var h uint64
	canHash := g.Sample == nil
	if canHash {
		h = hashGradientLUTSpec(g)
		if st.gradByHash != nil {
			for idx := st.gradByHash[h] - 1; idx >= 0; idx = st.gradEntries[idx].next {
				e := &st.gradEntries[idx]
				if e.hash == h && equalGradientLUTSpec(e.spec, g) {
					if st.gradByPtr == nil {
						st.gradByPtr = make(map[*GradientSpec]int, 8)
					}
					st.gradByPtr[g] = idx
					return e.lut, e.bgPx, e.hasBg, e.opaque
				}
			}
		}
	}
	const lutSize = 1024
	const lutMax = lutSize - 1
	lut := st.arena.allocGradLUT()
	hdrPeakNits := st.hdrPeakNits
	opaque := true
	for i := range lutSize {
		col := evalGradientColor(g, float64(i)/float64(lutMax))
		if hdrPeakNits > 0 {
			col = ToneMapHDR(col, hdrPeakNits)
		}
		px := col.ToRGBA8()
		if px.A != 255 {
			opaque = false
		}
		lut[i] = uint32(px.R) | uint32(px.G)<<8 | uint32(px.B)<<16 | uint32(px.A)<<24
	}
	var bgPx uint32
	hasBg := false
	if g.Background != nil {
		col := *g.Background
		if hdrPeakNits > 0 {
			col = ToneMapHDR(col, hdrPeakNits)
		}
		px := col.ToRGBA8()
		if px.A > 0 {
			bgPx = uint32(px.R) | uint32(px.G)<<8 | uint32(px.B)<<16 | uint32(px.A)<<24
			hasBg = true
		}
	}
	idx := len(st.gradEntries)
	prev := -1
	if canHash {
		if st.gradByHash == nil {
			st.gradByHash = make(map[uint64]int, 8)
		}
		prev = st.gradByHash[h] - 1
		st.gradByHash[h] = idx + 1
	}
	if st.gradByPtr == nil {
		st.gradByPtr = make(map[*GradientSpec]int, 8)
	}
	st.gradByPtr[g] = idx
	st.gradEntries = append(st.gradEntries, compiledGradLUT{
		spec:   g,
		hash:   h,
		lut:    lut,
		bgPx:   bgPx,
		hasBg:  hasBg,
		opaque: opaque,
		next:   prev,
	})
	return lut, bgPx, hasBg, opaque
}

// fillGradientSpansRGBA8 使用预编译1024级预乘RGBA8打包查找表高速渲染线性、双圆径向与扫描角渐变Span
// 入参: ras 解析光栅器, rule 填充规则, kind 渐变类型, g 渐变规格, paintInv 设备到渐变局部逆矩阵, lut 预编译查找表, bgPx 打包背景像素, hasBg 是否有背景色, opaque 查找表是否全不透明, blend 混合模式, target 目标RGBA8表面, origin 目标原点, tileRect 瓦片矩形, clipMask 可选裁剪掩码
func fillGradientSpansRGBA8(ras *analyticRasterizer, rule FillRule, kind PaintKind, g *GradientSpec, paintInv Matrix, lut *[1024]uint32, bgPx uint32, hasBg, opaque bool, blend BlendMode, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte) {
	const lutMax = 1023
	tw := tileRect.Dx()
	affine := paintInv.IsAffine()
	normalBlend := blend == BlendNormal
	if kind == PaintLinear {
		d := g.End.Sub(g.Start)
		lenSq := d.LenSq()
		var tdx, tdy, t00 float64
		if lenSq > 1e-18 {
			invLen := 1.0 / lenSq
			gx, gy := d.X*invLen, d.Y*invLen
			if affine {
				p := paintInv.AffineParams()
				tdx = p[0]*gx + p[1]*gy
				tdy = p[2]*gx + p[3]*gy
				t00 = (p[4]-g.Start.X)*gx + (p[5]-g.Start.Y)*gy
			}
		}
		fastPad := affine && g.Spread == SpreadPad && g.ExtendStart && g.ExtendEnd
		fastSpread := affine && g.ExtendStart && g.ExtendEnd && (g.Spread == SpreadRepeat || g.Spread == SpreadReflect)
		reflectSpread := g.Spread == SpreadReflect
		spreadScale := g.Period
		if spreadScale <= 0 {
			spreadScale = 1
		}
		if reflectSpread {
			spreadScale *= 2
		}
		invSpreadScale := 1.0 / spreadScale
		var gradTmp [tileSize * 4]byte
		ras.sweepBatch(rule, func(spans []aaSpan) {
			for _, sp := range spans {
				y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
				dy := y - origin.Y
				row := target.Data[dy*target.Stride:]
				mRow := (y - tileRect.Min.Y) * tw
				py := float64(y) + 0.5
				if fastSpread && normalBlend {
					count := x1 - x0
					tStart := t00 + (float64(x0)+0.5)*tdx + py*tdy
					u0 := tStart * invSpreadScale
					du := tdx * invSpreadScale
					if math.Abs(u0) < 1e9 && math.Abs(du) < 1e7 {
						f0 := u0 - math.Floor(u0)
						df := du - math.Floor(du)
						phase := uint32(fastRoundInt64(f0 * 4294967296.0))
						dphase := uint32(fastRoundInt64(df * 4294967296.0))
						if clipMask == nil {
							off := (x0 - origin.X) * 4
							if opaque && cov == 255 {
								simdFillLinearGradSpanSpread(row[off:], lut, phase, dphase, reflectSpread, count)
								continue
							}
							if count >= 4 {
								curPhase := phase
								for done := 0; done < count; done += tileSize {
									chunk := min(tileSize, count-done)
									simdFillLinearGradSpanSpread(gradTmp[:chunk*4], lut, curPhase, dphase, reflectSpread, chunk)
									simdBlendPremulRow(row[off+done*4:], gradTmp[:chunk*4], chunk, uint32(cov))
									curPhase += uint32(chunk) * dphase
								}
								continue
							}
						} else if count >= 4 {
							mask := clipMask[mRow+(x0-tileRect.Min.X) : mRow+(x1-tileRect.Min.X)]
							baseOff := x0 - origin.X
							i := 0
							for i < count {
								for i+8 <= count && binary.LittleEndian.Uint64(mask[i:]) == 0 {
									i += 8
								}
								for i < count && mask[i] == 0 {
									i++
								}
								if i >= count {
									break
								}
								if mask[i] == 255 {
									runStart := i
									i++
									for i+8 <= count && binary.LittleEndian.Uint64(mask[i:]) == ^uint64(0) {
										i += 8
									}
									for i < count && mask[i] == 255 {
										i++
									}
									runLen := i - runStart
									runPhase := phase + uint32(runStart)*dphase
									runOff := (baseOff + runStart) * 4
									if opaque && cov == 255 {
										simdFillLinearGradSpanSpread(row[runOff:], lut, runPhase, dphase, reflectSpread, runLen)
									} else {
										for done := 0; done < runLen; done += tileSize {
											chunk := min(tileSize, runLen-done)
											simdFillLinearGradSpanSpread(gradTmp[:chunk*4], lut, runPhase, dphase, reflectSpread, chunk)
											simdBlendPremulRow(row[runOff+done*4:], gradTmp[:chunk*4], chunk, uint32(cov))
											runPhase += uint32(chunk) * dphase
										}
									}
									continue
								}
								c := uint8(div255(uint32(cov) * uint32(mask[i])))
								if c != 0 {
									p := phase + uint32(i)*dphase
									var idx uint64
									if !reflectSpread {
										idx = (uint64(p)*1023 + (uint64(1) << 31)) >> 32
									} else {
										pm := uint32(int32(p) >> 31)
										mir := (p ^ pm) & 0x7FFFFFFF
										idx = (uint64(mir)*1023 + (uint64(1) << 30)) >> 31
									}
									px := lut[idx]
									a := uint8(px >> 24)
									if a != 0 {
										blendPixelRGBA8(row[(baseOff+i)*4:], uint8(px), uint8(px>>8), uint8(px>>16), a, c, BlendNormal)
									}
								}
								i++
							}
							continue
						}
					}
				}
				if fastPad {
					count := x1 - x0
					tStart := (t00 + (float64(x0)+0.5)*tdx + py*tdy) * float64(lutMax)
					dt := tdx * float64(lutMax)
					if normalBlend && clipMask == nil && cov == 255 {
						off := (x0 - origin.X) * 4
						tEnd := tStart + float64(count-1)*dt
						if opaque {
							if tStart <= 0 && tEnd <= 0 {
								simdFillSolid32(row[off:], lut[0], count)
								continue
							}
							if tStart >= lutMax && tEnd >= lutMax {
								simdFillSolid32(row[off:], lut[lutMax], count)
								continue
							}
							if dt == 0 {
								idx := 0
								if tStart >= float64(lutMax) {
									idx = lutMax
								} else if tStart > 0 {
									idx = int(tStart + 0.5)
								}
								simdFillSolid32(row[off:], lut[idx], count)
								continue
							}
							if math.Abs(tStart) < 1e9 && math.Abs(dt) < 1e7 {
								tf := fastRoundInt64(tStart*65536) + 32768
								dtf := fastRoundInt64(dt * 65536)
								endTF := tf + int64(count)*dtf
								const maxTF32 = int64(1) << 30
								const maxDTF32 = int64(1) << 28
								if tf >= -maxTF32 && tf <= maxTF32 && endTF >= -maxTF32 && endTF <= maxTF32 && dtf >= -maxDTF32 && dtf <= maxDTF32 {
									simdFillLinearGradSpanOpaque(row[off:], lut, int32(tf), int32(dtf), count)
									continue
								}
								for range count {
									idx := tf >> 16
									tf += dtf
									if idx < 0 {
										idx = 0
									} else if idx > lutMax {
										idx = lutMax
									}
									binary.LittleEndian.PutUint32(row[off:], lut[idx])
									off += 4
								}
								continue
							}
						}
						if count >= 4 && math.Abs(tStart) < 1e9 && math.Abs(dt) < 1e7 {
							tf := fastRoundInt64(tStart*65536) + 32768
							dtf := fastRoundInt64(dt * 65536)
							endTF := tf + int64(count)*dtf
							const maxTF32 = int64(1) << 30
							const maxDTF32 = int64(1) << 28
							if tf >= -maxTF32 && tf <= maxTF32 && endTF >= -maxTF32 && endTF <= maxTF32 && dtf >= -maxDTF32 && dtf <= maxDTF32 {
								curTF := int32(tf)
								stepTF := int32(dtf)
								for done := 0; done < count; done += tileSize {
									chunk := min(tileSize, count-done)
									simdFillLinearGradSpanOpaque(gradTmp[:chunk*4], lut, curTF, stepTF, chunk)
									simdBlendPremulRow(row[off+done*4:], gradTmp[:chunk*4], chunk, 255)
									curTF += int32(chunk) * stepTF
								}
								continue
							}
						}
						t := tStart
						for range count {
							idx := 0
							if t >= float64(lutMax) {
								idx = lutMax
							} else if t > 0 {
								idx = int(t + 0.5)
							}
							t += dt
							px := lut[idx]
							a := uint8(px >> 24)
							if a == 255 {
								binary.LittleEndian.PutUint32(row[off:], px)
							} else if a > 0 {
								blendPixelRGBA8(row[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, 255, BlendNormal)
							}
							off += 4
						}
						continue
					}
					if normalBlend && clipMask == nil && count >= 4 && math.Abs(tStart) < 1e9 && math.Abs(dt) < 1e7 {
						tf := fastRoundInt64(tStart*65536) + 32768
						dtf := fastRoundInt64(dt * 65536)
						endTF := tf + int64(count)*dtf
						const maxTF32 = int64(1) << 30
						const maxDTF32 = int64(1) << 28
						if tf >= -maxTF32 && tf <= maxTF32 && endTF >= -maxTF32 && endTF <= maxTF32 && dtf >= -maxDTF32 && dtf <= maxDTF32 {
							off := (x0 - origin.X) * 4
							curTF := int32(tf)
							stepTF := int32(dtf)
							for done := 0; done < count; done += tileSize {
								chunk := min(tileSize, count-done)
								simdFillLinearGradSpanOpaque(gradTmp[:chunk*4], lut, curTF, stepTF, chunk)
								simdBlendPremulRow(row[off+done*4:], gradTmp[:chunk*4], chunk, uint32(cov))
								curTF += int32(chunk) * stepTF
							}
							continue
						}
					}
					if normalBlend && clipMask != nil && count >= 4 && math.Abs(tStart) < 1e9 && math.Abs(dt) < 1e7 {
						tf := fastRoundInt64(tStart*65536) + 32768
						dtf := fastRoundInt64(dt * 65536)
						endTF := tf + int64(count)*dtf
						const maxTF32 = int64(1) << 30
						const maxDTF32 = int64(1) << 28
						if tf >= -maxTF32 && tf <= maxTF32 && endTF >= -maxTF32 && endTF <= maxTF32 && dtf >= -maxDTF32 && dtf <= maxDTF32 {
							mask := clipMask[mRow+(x0-tileRect.Min.X) : mRow+(x1-tileRect.Min.X)]
							baseOff := x0 - origin.X
							baseTF := int32(tf)
							stepTF := int32(dtf)
							i := 0
							for i < count {
								for i+8 <= count && binary.LittleEndian.Uint64(mask[i:]) == 0 {
									i += 8
								}
								for i < count && mask[i] == 0 {
									i++
								}
								if i >= count {
									break
								}
								if mask[i] == 255 {
									runStart := i
									i++
									for i+8 <= count && binary.LittleEndian.Uint64(mask[i:]) == ^uint64(0) {
										i += 8
									}
									for i < count && mask[i] == 255 {
										i++
									}
									runLen := i - runStart
									runTF := baseTF + int32(runStart)*stepTF
									runOff := (baseOff + runStart) * 4
									if opaque && cov == 255 {
										simdFillLinearGradSpanOpaque(row[runOff:], lut, runTF, stepTF, runLen)
									} else {
										for done := 0; done < runLen; done += tileSize {
											chunk := min(tileSize, runLen-done)
											simdFillLinearGradSpanOpaque(gradTmp[:chunk*4], lut, runTF, stepTF, chunk)
											simdBlendPremulRow(row[runOff+done*4:], gradTmp[:chunk*4], chunk, uint32(cov))
											runTF += int32(chunk) * stepTF
										}
									}
									continue
								}
								c := uint8(div255(uint32(cov) * uint32(mask[i])))
								if c != 0 {
									idx := (baseTF + int32(i)*stepTF) >> 16
									if idx < 0 {
										idx = 0
									} else if idx > lutMax {
										idx = lutMax
									}
									px := lut[idx]
									a := uint8(px >> 24)
									if a != 0 {
										blendPixelRGBA8(row[(baseOff+i)*4:], uint8(px), uint8(px>>8), uint8(px>>16), a, c, BlendNormal)
									}
								}
								i++
							}
							continue
						}
					}
					t := tStart
					for x := x0; x < x1; x++ {
						curT := t
						t += dt
						c := cov
						if clipMask != nil {
							mc := clipMask[mRow+(x-tileRect.Min.X)]
							if mc == 0 {
								continue
							}
							c = uint8(div255(uint32(cov) * uint32(mc)))
							if c == 0 {
								continue
							}
						}
						idx := 0
						if curT >= float64(lutMax) {
							idx = lutMax
						} else if curT > 0 {
							idx = int(curT + 0.5)
						}
						px := lut[idx]
						a := uint8(px >> 24)
						if a == 0 && normalBlend {
							continue
						}
						off := (x - origin.X) * 4
						if normalBlend && c == 255 && a == 255 {
							binary.LittleEndian.PutUint32(row[off:], px)
						} else {
							blendPixelRGBA8(row[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, c, blend)
						}
					}
					continue
				}
				t := t00 + (float64(x0)+0.5)*tdx + py*tdy
				for x := x0; x < x1; x++ {
					curT := t
					t += tdx
					if !affine {
						lp := paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: py})
						if lenSq > 1e-18 {
							curT = lp.Sub(g.Start).Dot(d) / lenSq
						} else {
							curT = 0
						}
					}
					c := cov
					if clipMask != nil {
						mc := clipMask[mRow+(x-tileRect.Min.X)]
						if mc == 0 {
							continue
						}
						c = uint8(div255(uint32(cov) * uint32(mc)))
						if c == 0 {
							continue
						}
					}
					mapped, ok := applySpread(curT, g.Spread, g.Period, g.ExtendStart, g.ExtendEnd)
					var px uint32
					if !ok {
						if !hasBg {
							continue
						}
						px = bgPx
					} else {
						idx := min(max(int(mapped*float64(lutMax)+0.5), 0), lutMax)
						px = lut[idx]
					}
					a := uint8(px >> 24)
					if a == 0 && normalBlend {
						continue
					}
					off := (x - origin.X) * 4
					if normalBlend && c == 255 && a == 255 {
						binary.LittleEndian.PutUint32(row[off:], px)
					} else {
						blendPixelRGBA8(row[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, c, blend)
					}
				}
			}
		})
		return
	}
	if kind == PaintSweep {
		span := g.EndAngle - g.StartAngle
		if math.Abs(span) <= 1e-12 {
			if !hasBg {
				return
			}
			r8, g8, b8, a8 := uint8(bgPx), uint8(bgPx>>8), uint8(bgPx>>16), uint8(bgPx>>24)
			ras.sweepBatch(rule, func(spans []aaSpan) {
				for _, sp := range spans {
					y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
					dy := y - origin.Y
					row := target.Data[dy*target.Stride:]
					if normalBlend && clipMask == nil {
						blendSolidSpanRGBA8(row[(x0-origin.X)*4:], r8, g8, b8, a8, cov, x1-x0)
						continue
					}
					mRow := (y - tileRect.Min.Y) * tw
					for x := x0; x < x1; x++ {
						c := cov
						if clipMask != nil {
							mc := clipMask[mRow+(x-tileRect.Min.X)]
							if mc == 0 {
								continue
							}
							c = uint8(div255(uint32(cov) * uint32(mc)))
						}
						if c != 0 {
							blendPixelRGBA8(row[(x-origin.X)*4:], r8, g8, b8, a8, c, blend)
						}
					}
				}
			})
			return
		}
		reverse := span < 0
		absSpan := span
		if reverse {
			absSpan = -span
		}
		invSpan := 1.0 / absSpan
		scaleLUT := float64(lutMax) * invSpan
		fastPad := affine && g.Spread == SpreadPad && g.ExtendStart && g.ExtendEnd
		m0, m1, m2, m3, m4, m5 := paintInv[0], paintInv[1], paintInv[2], paintInv[3], paintInv[4], paintInv[5]
		const twoPi = 2 * math.Pi
		startAng := math.Mod(g.StartAngle, twoPi)
		if startAng < 0 {
			startAng += twoPi
		}
		fastSweepSIMD := affine && normalBlend && (g.Spread == SpreadPad || g.Spread == SpreadRepeat || g.Spread == SpreadReflect)
		var swParams sweepGradSpanParams
		var swDirectOpaque bool
		if fastSweepSIMD {
			spPer := g.Period
			if spPer <= 0 {
				spPer = 1
			}
			swParams = sweepGradSpanParams{
				m0:       m0,
				m3:       m3,
				startAng: startAng,
				invSpan:  invSpan,
				invPer:   1.0 / spPer,
				bgPx:     bgPx,
			}
			if reverse {
				swParams.reverse = 1
			}
			switch g.Spread {
			case SpreadRepeat:
				swParams.spread = 1
			case SpreadReflect:
				swParams.spread = 2
			}
			if g.ExtendStart {
				swParams.extStart = 1
			}
			if g.ExtendEnd {
				swParams.extEnd = 1
			}
			if hasBg {
				swParams.hasBg = 1
			}
			swDirectOpaque = opaque && ((g.ExtendStart && g.ExtendEnd) || (hasBg && bgPx>>24 == 255))
		}
		var sweepTmp [tileSize * 4]byte
		ras.sweepBatch(rule, func(spans []aaSpan) {
			for _, sp := range spans {
				y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
				dy := y - origin.Y
				row := target.Data[dy*target.Stride:]
				mRow := (y - tileRect.Min.Y) * tw
				py := float64(y) + 0.5
				px0 := float64(x0) + 0.5
				lx := m0*px0 + m1*py + m2 - g.Start.X
				ly := m3*px0 + m4*py + m5 - g.Start.Y
				if fastSweepSIMD && clipMask == nil && x1-x0 >= 4 {
					count := x1 - x0
					off := (x0 - origin.X) * 4
					if swDirectOpaque && cov == 255 {
						simdFillSweepGradSpan(row[off:], lut, &swParams, lx, ly, count)
						continue
					}
					curLX, curLY := lx, ly
					for done := 0; done < count; done += tileSize {
						chunk := min(tileSize, count-done)
						simdFillSweepGradSpan(sweepTmp[:chunk*4], lut, &swParams, curLX, curLY, chunk)
						simdBlendPremulRow(row[off+done*4:], sweepTmp[:chunk*4], chunk, uint32(cov))
						curLX += float64(chunk) * m0
						curLY += float64(chunk) * m3
					}
					continue
				}
				if normalBlend && fastPad && opaque && clipMask == nil && cov == 255 {
					off := (x0 - origin.X) * 4
					for range x1 - x0 {
						ang := math.Atan2(ly, lx) - startAng
						lx += m0
						ly += m3
						if reverse {
							ang = -ang
						}
						if ang < 0 {
							ang += twoPi
							if ang < 0 {
								ang += twoPi
							}
						}
						if ang >= twoPi {
							ang -= twoPi
						}
						idx := int(ang*scaleLUT + 0.5)
						if idx < 0 {
							idx = 0
						} else if idx > lutMax {
							idx = lutMax
						}
						binary.LittleEndian.PutUint32(row[off:], lut[idx])
						off += 4
					}
					continue
				}
				for x := x0; x < x1; x++ {
					var rx, ry float64
					if affine {
						rx, ry = lx, ly
						lx += m0
						ly += m3
					} else {
						lp := paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: py})
						rx, ry = lp.X-g.Start.X, lp.Y-g.Start.Y
					}
					c := cov
					if clipMask != nil {
						mc := clipMask[mRow+(x-tileRect.Min.X)]
						if mc == 0 {
							continue
						}
						c = uint8(div255(uint32(cov) * uint32(mc)))
						if c == 0 {
							continue
						}
					}
					ang := math.Atan2(ry, rx) - startAng
					if reverse {
						ang = -ang
					}
					if ang < 0 {
						ang += twoPi
						if ang < 0 {
							ang += twoPi
						}
					}
					if ang >= twoPi {
						ang -= twoPi
					}
					mapped, ok := applySpread(ang*invSpan, g.Spread, g.Period, g.ExtendStart, g.ExtendEnd)
					var px uint32
					if !ok {
						if !hasBg {
							continue
						}
						px = bgPx
					} else {
						idx := min(max(int(mapped*float64(lutMax)+0.5), 0), lutMax)
						px = lut[idx]
					}
					a := uint8(px >> 24)
					if a == 0 && normalBlend {
						continue
					}
					off := (x - origin.X) * 4
					if normalBlend && c == 255 && a == 255 {
						binary.LittleEndian.PutUint32(row[off:], px)
					} else {
						blendPixelRGBA8(row[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, c, blend)
					}
				}
			}
		})
		return
	}
	m0, m1, m2, m3, m4, m5 := paintInv[0], paintInv[1], paintInv[2], paintInv[3], paintInv[4], paintInv[5]
	concentric := affine && g.Start == g.End && g.R0 == 0 && g.R1 > 1e-12
	fastConcentricPad := concentric && g.Spread == SpreadPad && g.ExtendStart && g.ExtendEnd
	fastConcentricSpread := concentric && g.ExtendStart && g.ExtendEnd && (g.Spread == SpreadRepeat || g.Spread == SpreadReflect)
	radialReflect := g.Spread == SpreadReflect
	var invR1, scaleRadialLUT, invRadialPeriod float64
	var r1Sq float64
	if concentric {
		invR1 = 1.0 / g.R1
		scaleRadialLUT = float64(lutMax) * invR1
		r1Sq = g.R1 * g.R1
		rPer := g.Period
		if rPer <= 0 {
			rPer = 1
		}
		invRadialPeriod = invR1 / rPer
	}
	var tcParams twoCircleRadialSpanParams
	fastTwoCirclePad := false
	if !concentric && affine && g.Spread == SpreadPad {
		tdx := g.End.X - g.Start.X
		tdy := g.End.Y - g.Start.Y
		tdr := g.R1 - g.R0
		ta := tdx*tdx + tdy*tdy - tdr*tdr
		if math.Abs(ta) > 1e-12 {
			fastTwoCirclePad = true
			tcParams = twoCircleRadialSpanParams{
				c0x:  g.Start.X,
				c0y:  g.Start.Y,
				dx:   tdx,
				dy:   tdy,
				r0:   g.R0,
				dr:   tdr,
				r0Sq: g.R0 * g.R0,
				a:    ta,
				m0:   m0,
				m3:   m3,
				bgPx: bgPx,
			}
			if g.ExtendStart {
				tcParams.extStart = 1
			}
			if g.ExtendEnd {
				tcParams.extEnd = 1
			}
			if hasBg {
				tcParams.hasBg = 1
			}
		}
	}
	var radialTmp [tileSize * 4]byte
	ras.sweepBatch(rule, func(spans []aaSpan) {
		for _, sp := range spans {
			y, x0, x1, cov := int(sp.y), int(sp.x0), int(sp.x1), sp.cov
			dy := y - origin.Y
			row := target.Data[dy*target.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			py := float64(y) + 0.5
			px0 := float64(x0) + 0.5
			lx := m0*px0 + m1*py + m2
			ly := m3*px0 + m4*py + m5
			if normalBlend && fastConcentricPad && clipMask == nil {
				count := x1 - x0
				rx := lx - g.Start.X
				ry := ly - g.Start.Y
				off := (x0 - origin.X) * 4
				if opaque && cov == 255 {
					simdFillRadialGradSpanOpaque(row[off:], lut, rx, ry, m0, m3, scaleRadialLUT, r1Sq, count)
					continue
				}
				if count >= 4 {
					for done := 0; done < count; done += tileSize {
						chunk := min(tileSize, count-done)
						simdFillRadialGradSpanOpaque(radialTmp[:chunk*4], lut, rx, ry, m0, m3, scaleRadialLUT, r1Sq, chunk)
						simdBlendPremulRow(row[off+done*4:], radialTmp[:chunk*4], chunk, uint32(cov))
						rx += float64(chunk) * m0
						ry += float64(chunk) * m3
					}
					continue
				}
			}
			if normalBlend && fastConcentricSpread && clipMask == nil {
				count := x1 - x0
				rx := lx - g.Start.X
				ry := ly - g.Start.Y
				off := (x0 - origin.X) * 4
				if opaque && cov == 255 {
					simdFillRadialGradSpanSpread(row[off:], lut, rx, ry, m0, m3, invRadialPeriod, radialReflect, count)
					continue
				}
				if count >= 4 {
					for done := 0; done < count; done += tileSize {
						chunk := min(tileSize, count-done)
						simdFillRadialGradSpanSpread(radialTmp[:chunk*4], lut, rx, ry, m0, m3, invRadialPeriod, radialReflect, chunk)
						simdBlendPremulRow(row[off+done*4:], radialTmp[:chunk*4], chunk, uint32(cov))
						rx += float64(chunk) * m0
						ry += float64(chunk) * m3
					}
					continue
				}
			}
			if normalBlend && fastTwoCirclePad && clipMask == nil && x1-x0 >= 4 {
				count := x1 - x0
				off := (x0 - origin.X) * 4
				if opaque && cov == 255 && hasBg && bgPx>>24 == 255 {
					simdFillTwoCircleRadialGradSpan(row[off:], lut, &tcParams, lx, ly, count)
					continue
				}
				curLX, curLY := lx, ly
				for done := 0; done < count; done += tileSize {
					chunk := min(tileSize, count-done)
					simdFillTwoCircleRadialGradSpan(radialTmp[:chunk*4], lut, &tcParams, curLX, curLY, chunk)
					simdBlendPremulRow(row[off+done*4:], radialTmp[:chunk*4], chunk, uint32(cov))
					curLX += float64(chunk) * m0
					curLY += float64(chunk) * m3
				}
				continue
			}
			for x := x0; x < x1; x++ {
				var lp Point
				if affine {
					lp = Point{X: lx, Y: ly}
					lx += m0
					ly += m3
				} else {
					lp = paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: py})
				}
				c := cov
				if clipMask != nil {
					mc := clipMask[mRow+(x-tileRect.Min.X)]
					if mc == 0 {
						continue
					}
					c = uint8(div255(uint32(cov) * uint32(mc)))
					if c == 0 {
						continue
					}
				}
				var val float64
				var ok bool
				if concentric {
					rx, ry := lp.X-g.Start.X, lp.Y-g.Start.Y
					val, ok = math.Sqrt(rx*rx+ry*ry)*invR1, true
				} else {
					val, ok = solveTwoCircleRadial(g.Start, g.R0, g.End, g.R1, lp, g.ExtendStart, g.ExtendEnd)
				}
				var px uint32
				if ok {
					if mapped, mok := applySpread(val, g.Spread, g.Period, g.ExtendStart, g.ExtendEnd); mok {
						idx := min(max(int(mapped*float64(lutMax)+0.5), 0), lutMax)
						px = lut[idx]
					} else if hasBg {
						px = bgPx
					} else {
						continue
					}
				} else if hasBg {
					px = bgPx
				} else {
					continue
				}
				a := uint8(px >> 24)
				if a == 0 && normalBlend {
					continue
				}
				off := (x - origin.X) * 4
				if normalBlend && c == 255 && a == 255 {
					binary.LittleEndian.PutUint32(row[off:], px)
				} else {
					blendPixelRGBA8(row[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, c, blend)
				}
			}
		}
	})
}

// compileMeshBVH 针对网格着色器在可选预算约束下预构建只读BVH并按设备缩放换算曲面片局部平直度容差
// 入参: b 可选预算跟踪器, paint 着色器, mat 设备变换矩阵, tol 设备像素容差
// 返回: *meshBVH 预编译网格加速结构, error 取消或预算错误
func compileMeshBVH(b *budget, paint Paint, mat Matrix, tol float64) (*meshBVH, error) {
	if paint.Kind != PaintMesh || paint.Mesh == nil {
		return nil, nil
	}
	scale := mat.Mul(normalizeMatrix(paint.Mesh.Matrix)).MaxScale()
	localTol := tol / max(scale, 1e-6)
	return buildMeshBVHBudget(b, paint.Mesh, localTol)
}

// initPaintSpanEval 在进入扫描行循环前一次性预计算着色器仿射参数、采样尺度、底纹周期步长与预乘纯色
// 入参: cmd 编译后的渲染热头, arena 冷数据仓库, toneMap 是否需要HDR色调映射, hdrPeakNits HDR峰值亮度
// 返回: paintSpanEval Span级着色器求值器
func initPaintSpanEval(cmd *compiledOp, arena *compiledOpArena, toneMap bool, hdrPeakNits float64) paintSpanEval {
	if cmd.paintIdx < 0 {
		col := cmd.solidColor
		if toneMap {
			col = ToneMapHDR(col, hdrPeakNits)
		}
		return paintSpanEval{
			kind:        PaintSolid,
			solidPremul: col.Premul(),
			valid:       col.A > 0,
			toneMap:     toneMap,
			hdrPeakNits: hdrPeakNits,
		}
	}
	pd := &arena.paints[cmd.paintIdx]
	hasPaintInv := cmd.flags&opFlagHasPaintInv != 0
	e := paintSpanEval{
		kind:        pd.paint.Kind,
		paint:       pd.paint,
		mesh:        pd.mesh,
		paintInv:    pd.paintInv,
		toneMap:     toneMap,
		hdrPeakNits: hdrPeakNits,
	}
	if hasPaintInv {
		e.affine = pd.paintInv.IsAffine()
		e.m0, e.m1, e.m2 = pd.paintInv[0], pd.paintInv[1], pd.paintInv[2]
		e.m3, e.m4, e.m5 = pd.paintInv[3], pd.paintInv[4], pd.paintInv[5]
	}
	switch e.kind {
	case PaintSolid:
		col := e.paint.Color
		if toneMap {
			col = ToneMapHDR(col, hdrPeakNits)
		}
		e.solidPremul = col.Premul()
		e.valid = col.A > 0
	case PaintLinear, PaintRadial, PaintSweep:
		e.valid = hasPaintInv && e.paint.Gradient != nil
	case PaintMesh:
		e.valid = hasPaintInv && e.mesh != nil
	case PaintImage:
		if hasPaintInv && e.paint.Image != nil && e.paint.Image.Surface != nil {
			e.valid = true
			e.scaleX = math.Hypot(e.m0, e.m3)
			e.scaleY = math.Hypot(e.m1, e.m4)
			e.imgOpacity = e.paint.Image.Opacity
			if e.paint.Image.AlphaMask {
				mc := e.paint.Image.MaskColor
				if toneMap {
					mc = ToneMapHDR(mc, hdrPeakNits)
				}
				e.imgMaskCol = mc
			}
		}
	case PaintPattern:
		if hasPaintInv && pd.patternSurf != nil && e.paint.Pattern != nil {
			tile := pd.patternTile
			xStep := e.paint.Pattern.XStep
			if xStep <= DefaultEpsilon {
				xStep = tile.Width()
			}
			yStep := e.paint.Pattern.YStep
			if yStep <= DefaultEpsilon {
				yStep = tile.Height()
			}
			if xStep > DefaultEpsilon && yStep > DefaultEpsilon && tile.Width() > DefaultEpsilon && tile.Height() > DefaultEpsilon {
				e.valid = true
				e.patSurf = pd.patternSurf
				e.patTile = tile
				e.xStep = xStep
				e.yStep = yStep
				e.patUScale = float64(pd.patternSurf.Width) / tile.Width()
				e.patVScale = float64(pd.patternSurf.Height) / tile.Height()
				e.patSpread = SpreadNone
				if math.Abs(xStep-tile.Width()) <= DefaultEpsilon && math.Abs(yStep-tile.Height()) <= DefaultEpsilon {
					e.patSpread = SpreadRepeat
				}
				e.scaleX = math.Hypot(e.m0, e.m3) * e.patUScale
				e.scaleY = math.Hypot(e.m1, e.m4) * e.patVScale
				if e.affine {
					e.patStepX = math.Mod(e.m0, xStep)
					e.patStepY = math.Mod(e.m3, yStep)
				}
			}
		}
	case PaintShader:
		e.valid = hasPaintInv && e.paint.Shader != nil && e.paint.Shader.Sample != nil
	}
	return e
}

// applyPremulToneMap 对预乘浮点颜色安全执行HDR色调映射并返回预乘结果
// 入参: pm 预乘颜色, hdrPeakNits HDR峰值亮度
// 返回: Color 色调映射后的预乘颜色
func applyPremulToneMap(pm Color, hdrPeakNits float64) Color {
	if pm.A <= 1e-6 {
		return Transparent
	}
	invA := 1 / pm.A
	return ToneMapHDR(Color{R: pm.R * invA, G: pm.G * invA, B: pm.B * invA, A: pm.A}, hdrPeakNits).Premul()
}

// evalGradientLUTAt 在渐变局部坐标点处从预编译1024级预乘RGBA8查找表求值打包像素
// 入参: kind 渐变类型, g 渐变规格, lut 1024级预乘查找表, bgPx 打包背景像素, hasBg 是否有背景色, lp 渐变局部坐标
// 返回: uint32 打包预乘RGBA8像素, bool 是否命中有效像素
func evalGradientLUTAt(kind PaintKind, g *GradientSpec, lut *[1024]uint32, bgPx uint32, hasBg bool, lp Point) (uint32, bool) {
	const lutMax = 1023
	var t float64
	ok := true
	switch kind {
	case PaintLinear:
		d := g.End.Sub(g.Start)
		lenSq := d.LenSq()
		if lenSq > 1e-18 {
			t = lp.Sub(g.Start).Dot(d) / lenSq
		}
	case PaintRadial:
		t, ok = solveTwoCircleRadial(g.Start, g.R0, g.End, g.R1, lp, g.ExtendStart, g.ExtendEnd)
	case PaintSweep:
		span := g.EndAngle - g.StartAngle
		if math.Abs(span) <= 1e-12 {
			ok = false
		} else {
			const twoPi = 2 * math.Pi
			startAng := math.Mod(g.StartAngle, twoPi)
			if startAng < 0 {
				startAng += twoPi
			}
			ang := math.Atan2(lp.Y-g.Start.Y, lp.X-g.Start.X) - startAng
			if span < 0 {
				ang = -ang
				span = -span
			}
			for ang < 0 {
				ang += twoPi
			}
			for ang >= twoPi {
				ang -= twoPi
			}
			t = ang / span
		}
	default:
		return 0, false
	}
	if ok {
		if mapped, mok := applySpread(t, g.Spread, g.Period, g.ExtendStart, g.ExtendEnd); mok {
			idx := min(max(int(mapped*float64(lutMax)+0.5), 0), lutMax)
			return lut[idx], true
		}
	}
	if hasBg {
		return bgPx, true
	}
	return 0, false
}

// compilePatternSurface 在场景编译阶段按各向异性缩放预光栅化底纹单元（支持重叠平铺周期合并与帧内懒建去重缓存）
// 入参: b 预算跟踪器, arena 冷数据仓库, paint 着色器, mat 图元设备矩阵, cache 帧内底纹缓存指针
// 返回: *Surface 底纹单元表面, Rect 逻辑底纹单元区域, error 内存限额或渲染错误
func compilePatternSurface(b *budget, arena *compiledOpArena, paint Paint, mat Matrix, cache *map[patternCacheKey]compiledPattern) (*Surface, Rect, error) {
	if paint.Kind != PaintPattern || paint.Pattern == nil {
		return nil, Rect{}, nil
	}
	pat := paint.Pattern
	if pat.Surface != nil {
		bl := pat.Bounds
		if bl.Empty() {
			bl = RectXYWH(0, 0, float64(pat.Surface.Width), float64(pat.Surface.Height))
		}
		return pat.Surface, bl, nil
	}
	if pat.Scene == nil || pat.Bounds.Empty() {
		return nil, Rect{}, nil
	}
	xStep := pat.XStep
	if xStep <= DefaultEpsilon {
		xStep = pat.Bounds.Width()
	}
	yStep := pat.YStep
	if yStep <= DefaultEpsilon {
		yStep = pat.Bounds.Height()
	}
	overlapX := pat.Bounds.Width() > xStep+DefaultEpsilon
	overlapY := pat.Bounds.Height() > yStep+DefaultEpsilon
	tile := pat.Bounds
	if overlapX || overlapY {
		tile = RectXYWH(pat.Bounds.Min.X, pat.Bounds.Min.Y, xStep, yStep)
	}
	totalMat := mat.Mul(normalizeMatrix(pat.Matrix))
	scaleX := max(math.Hypot(totalMat[0], totalMat[3]), 1)
	scaleY := max(math.Hypot(totalMat[1], totalMat[4]), 1)
	w := min(max(int(math.Ceil(tile.Width()*scaleX)), 1), 2048)
	h := min(max(int(math.Ceil(tile.Height()*scaleY)), 1), 2048)
	key := patternCacheKey{
		sceneID: pat.Scene.ID(),
		bounds:  pat.Bounds,
		xStep:   xStep,
		yStep:   yStep,
		w:       w,
		h:       h,
	}
	if cache != nil && *cache != nil {
		if hit, ok := (*cache)[key]; ok {
			return hit.surf, hit.tile, nil
		}
	}
	memBytes := int64(w) * int64(h) * 4
	if err := b.addMemory(memBytes); err != nil {
		return nil, Rect{}, err
	}
	surf, err := AcquireSurface(w, h, PixelRGBA8Premul, SRGB())
	if err != nil {
		b.releaseMemory(memBytes)
		return nil, Rect{}, err
	}
	sx := float64(w) / tile.Width()
	sy := float64(h) / tile.Height()
	baseMat := Scale(sx, sy).Mul(Translate(-tile.Min.X, -tile.Min.Y))
	if !overlapX && !overlapY {
		if err := Render(b.ctx, pat.Scene, surf, RenderOptions{Transform: baseMat, ColorSpace: SRGB(), Workers: 1, Limits: b.limits}); err != nil {
			surf.Release()
			b.releaseMemory(memBytes)
			return nil, Rect{}, err
		}
	} else {
		ixMin := 0
		if overlapX {
			ixMin = -int(math.Ceil(pat.Bounds.Width()/xStep)) + 1
		}
		iyMin := 0
		if overlapY {
			iyMin = -int(math.Ceil(pat.Bounds.Height()/yStep)) + 1
		}
		if ixMin < -7 {
			ixMin = -7
		}
		if iyMin < -7 {
			iyMin = -7
		}
		for iy := iyMin; iy <= 0; iy++ {
			for ix := ixMin; ix <= 0; ix++ {
				m := baseMat.Mul(Translate(float64(ix)*xStep, float64(iy)*yStep))
				if err := Render(b.ctx, pat.Scene, surf, RenderOptions{Transform: m, ColorSpace: SRGB(), Workers: 1, Limits: b.limits}); err != nil {
					surf.Release()
					b.releaseMemory(memBytes)
					return nil, Rect{}, err
				}
			}
		}
	}
	if arena != nil {
		arena.patSurfaces = append(arena.patSurfaces, surf)
	}
	if cache != nil {
		if *cache == nil {
			*cache = make(map[patternCacheKey]compiledPattern)
		}
		(*cache)[key] = compiledPattern{surf: surf, tile: tile}
	}
	return surf, tile, nil
}

// collapseSubpixelPattern 在周期平铺底纹单元于双轴均小于单设备像素时折叠为精确周期均值纯色，消除亚像素摩尔纹与高倍率盒式采样开销
// 入参: paint 底纹着色器, patSurf 预渲染底纹单元表面, patTile 逻辑底纹单元区域, paintInv 逆变换矩阵, hasPaintInv 逆矩阵是否有效
// 返回: Paint 折叠后的纯色着色器, bool 是否命中亚像素折叠
func collapseSubpixelPattern(paint Paint, patSurf *Surface, patTile Rect, paintInv Matrix, hasPaintInv bool) (Paint, bool) {
	if paint.Kind != PaintPattern || paint.Pattern == nil || paint.Pattern.Filter != FilterAuto || patSurf == nil || !hasPaintInv || !paintInv.IsAffine() || !patSurf.Space.IsSRGB() {
		return Paint{}, false
	}
	xStep := paint.Pattern.XStep
	if xStep <= DefaultEpsilon {
		xStep = patTile.Width()
	}
	yStep := paint.Pattern.YStep
	if yStep <= DefaultEpsilon {
		yStep = patTile.Height()
	}
	if xStep <= DefaultEpsilon || yStep <= DefaultEpsilon {
		return Paint{}, false
	}
	if math.Abs(xStep-patTile.Width()) > DefaultEpsilon || math.Abs(yStep-patTile.Height()) > DefaultEpsilon {
		return Paint{}, false
	}
	sx := math.Hypot(paintInv[0], paintInv[3]) * (float64(patSurf.Width) / patTile.Width())
	sy := math.Hypot(paintInv[1], paintInv[4]) * (float64(patSurf.Height) / patTile.Height())
	if sx < float64(patSurf.Width) || sy < float64(patSurf.Height) {
		return Paint{}, false
	}
	n := patSurf.Width * patSurf.Height
	if n <= 0 || n > 65536 {
		return Paint{}, false
	}
	var sumR, sumG, sumB, sumA float64
	if patSurf.Format == PixelRGBA8Premul {
		for y := range patSurf.Height {
			row := patSurf.Data[y*patSurf.Stride:]
			for x := range patSurf.Width {
				o := x * 4
				sumR += float64(row[o])
				sumG += float64(row[o+1])
				sumB += float64(row[o+2])
				sumA += float64(row[o+3])
			}
		}
		inv := 1.0 / (float64(n) * 255.0)
		sumR *= inv
		sumG *= inv
		sumB *= inv
		sumA *= inv
	} else {
		for y := range patSurf.Height {
			for x := range patSurf.Width {
				p := patSurf.PixelPremulAt(x, y)
				sumR += float64(p.R)
				sumG += float64(p.G)
				sumB += float64(p.B)
				sumA += float64(p.A)
			}
		}
		inv := 1.0 / float64(n)
		sumR *= inv
		sumG *= inv
		sumB *= inv
		sumA *= inv
	}
	if sumA <= 1e-6 {
		return Solid(Transparent), true
	}
	return Solid(Color{R: float32(sumR / sumA), G: float32(sumG / sumA), B: float32(sumB / sumA), A: float32(sumA)}), true
}

// affineRowRange 求解满足lo<=start+x*delta<=hi的整数X子区间[x0,x1)，避免循环内逐像素边界判断
// 入参: start 行基值, delta 步进增量, lo 下界, hi 上界, minX 裁剪起点, maxX 裁剪终点
// 返回: int 有效起点, int 有效终点
func affineRowRange(start, delta, lo, hi float64, minX, maxX int) (int, int) {
	if minX >= maxX {
		return minX, minX
	}
	if delta == 0 {
		if start < lo || start > hi {
			return minX, minX
		}
		return minX, maxX
	}
	t0 := (lo - start) / delta
	t1 := (hi - start) / delta
	if delta < 0 {
		t0, t1 = t1, t0
	}
	x0 := minX
	if t0 > float64(minX) {
		if t0 >= float64(maxX) {
			return minX, minX
		}
		x0 = int(math.Ceil(t0))
	}
	x1 := maxX
	if t1 < float64(maxX-1) {
		if t1 < float64(minX) {
			return minX, minX
		}
		x1 = int(math.Floor(t1)) + 1
	}
	if x0 >= x1 {
		return minX, minX
	}
	return x0, x1
}

// perspectiveAreaScale 按目标裁剪区域内局部雅可比偏导估算透视投影源纹理采样步长
// 入参: inv 逆透视矩阵, clipRect 目标像素裁剪矩形, dstRect 逻辑目标矩形, sxToPix 水平像素换算比, syToPix 垂直像素换算比
// 返回: float64 水平采样步长, float64 垂直采样步长
func perspectiveAreaScale(inv Matrix, clipRect image.Rectangle, dstRect Rect, sxToPix, syToPix float64) (float64, float64) {
	m0, m1, m2 := inv[0], inv[1], inv[2]
	m3, m4, m5 := inv[3], inv[4], inv[5]
	m6, m7, m8 := inv[6], inv[7], inv[8]
	x0 := float64(clipRect.Min.X) + 0.5
	x1 := float64(clipRect.Max.X) - 0.5
	xm := (x0 + x1) * 0.5
	y0 := float64(clipRect.Min.Y) + 0.5
	y1 := float64(clipRect.Max.Y) - 0.5
	ym := (y0 + y1) * 0.5
	xs := [3]float64{x0, xm, x1}
	ys := [3]float64{y0, ym, y1}
	var inSX, inSY, allSX, allSY float64
	hasIn, hasAny := false, false
	for _, py := range ys {
		for _, px := range xs {
			cw := m6*px + m7*py + m8
			if math.Abs(cw) <= 1e-12 {
				continue
			}
			invW := 1.0 / cw
			lx := (m0*px + m1*py + m2) * invW
			ly := (m3*px + m4*py + m5) * invW
			absInvW := math.Abs(invW)
			sx := math.Hypot(m0-m6*lx, m1-m7*lx) * absInvW * sxToPix
			sy := math.Hypot(m3-m6*ly, m4-m7*ly) * absInvW * syToPix
			if !hasAny {
				allSX, allSY, hasAny = sx, sy, true
			} else {
				allSX = max(allSX, sx)
				allSY = max(allSY, sy)
			}
			if lx >= dstRect.Min.X && lx <= dstRect.Max.X && ly >= dstRect.Min.Y && ly <= dstRect.Max.Y {
				if !hasIn {
					inSX, inSY, hasIn = sx, sy, true
				} else {
					inSX = max(inSX, sx)
					inSY = max(inSY, sy)
				}
			}
		}
	}
	if hasIn {
		return inSX, inSY
	}
	if hasAny {
		return allSX, allSY
	}
	return 2, 2
}

// drawTransformedImage 将经过仿射或透视变换的像素表面采样并合成至当前目标表面，轴对齐走可分离两遍，仿射双线性内区走16.16定点DDA
// 入参: cmd 图像热头, img 图像冷数据, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 裁剪掩码, ks 可选挖空状态, ng 可选非隔离透明组, tr 可选形状跟踪器
func drawTransformedImage(cmd *compiledOp, img *compiledImageData, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, ks *knockoutState, ng *nonIsolatedGroup, tr *shapeTracker) {
	trackAlpha := ng != nil && len(ng.alpha) > 0
	if tr == nil && !trackAlpha && drawAxisAlignedImage(img, cmd.blend, target, origin, tileRect, clipRect, clipMask, ks) {
		return
	}
	src := img.surface
	dstW, dstH := img.dstRect.Width(), img.dstRect.Height()
	if dstW <= 0 || dstH <= 0 {
		return
	}
	sxToPix := float64(src.Width) / dstW
	syToPix := float64(src.Height) / dstH
	tw := tileRect.Dx()
	blend := cmd.blend
	affine := img.invMatrix.IsAffine()
	const inv255 = float32(1.0 / 255.0)
	if affine {
		scaleX := math.Hypot(img.invMatrix[0], img.invMatrix[3]) * sxToPix
		scaleY := math.Hypot(img.invMatrix[1], img.invMatrix[4]) * syToPix
		m0, m1, m2, m3, m4, m5 := img.invMatrix[0], img.invMatrix[1], img.invMatrix[2], img.invMatrix[3], img.invMatrix[4], img.invMatrix[5]
		dux := m0 * sxToPix
		dvx := m3 * syToPix
		srcWf, srcHf := float64(src.Width), float64(src.Height)
		filter := img.filter
		if filter == FilterAuto {
			if scaleX <= 1.5 && scaleY <= 1.5 {
				filter = FilterBilinear
			}
		}
		if src.Format == PixelRGBA8Premul && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() && src.Space.IsSRGB() && ks == nil && tr == nil && !trackAlpha && filter == FilterBilinear && src.Width > 1 && src.Height > 1 {
			wMax, hMax := src.Width-1, src.Height-1
			opacity := img.opacity
			op16 := uint32(65536)
			if opacity < 1 {
				op16 = uint32(math.Round(float64(opacity) * 65536.0))
			}
			sData, sStride := src.Data, src.Stride
			canDDA := src.Width < 32767 && src.Height < 32767 && math.Abs(dux) < 16384 && math.Abs(dvx) < 16384
			duFix := fastRoundInt64(dux * 65536.0)
			dvFix := fastRoundInt64(dvx * 65536.0)
			maxUFix := int64(wMax) << 16
			maxVFix := int64(hMax) << 16
			uInHi := float64(wMax) + 0.498
			vInHi := float64(hMax) + 0.498
			fastOpaqueInner := opacity == 1 && blend == BlendNormal && clipMask == nil && src.Opaque
			var sampleTmp [tileSize * 4]byte
			sampleEdge := func(dRow []byte, mRow int, uRow, vRow float64, x0, x1 int) {
				for x := x0; x < x1; x++ {
					fxIdx := float64(x)
					cu := uRow + fxIdx*dux
					cv := vRow + fxIdx*dvx
					if cu < 0 || cu > srcWf || cv < 0 || cv > srcHf {
						continue
					}
					cov := uint8(255)
					if clipMask != nil {
						cov = clipMask[mRow+(x-tileRect.Min.X)]
						if cov == 0 {
							continue
						}
					}
					fx, fy := cu-0.5, cv-0.5
					ix := int(math.Floor(fx))
					iy := int(math.Floor(fy))
					tx := float32(fx - float64(ix))
					ty := float32(fy - float64(iy))
					ix0 := min(max(ix, 0), wMax)
					ix1 := min(max(ix+1, 0), wMax)
					iy0 := min(max(iy, 0), hMax)
					iy1 := min(max(iy+1, 0), hMax)
					r0 := sData[iy0*sStride:]
					r1 := sData[iy1*sStride:]
					o0, o1 := ix0*4, ix1*4
					ux, uy := 1-tx, 1-ty
					w00, w10, w01, w11 := ux*uy, tx*uy, ux*ty, tx*ty
					af := float32(r0[o0+3])*w00 + float32(r0[o1+3])*w10 + float32(r1[o0+3])*w01 + float32(r1[o1+3])*w11
					if opacity < 1 {
						af *= opacity
					}
					if af < 0.000255 && blend == BlendNormal {
						continue
					}
					rf := float32(r0[o0])*w00 + float32(r0[o1])*w10 + float32(r1[o0])*w01 + float32(r1[o1])*w11
					gf := float32(r0[o0+1])*w00 + float32(r0[o1+1])*w10 + float32(r1[o0+1])*w01 + float32(r1[o1+1])*w11
					bf := float32(r0[o0+2])*w00 + float32(r0[o1+2])*w10 + float32(r1[o0+2])*w01 + float32(r1[o1+2])*w11
					if opacity < 1 {
						rf *= opacity
						gf *= opacity
						bf *= opacity
					}
					r8 := uint8(min(uint32(rf+0.5), 255))
					g8 := uint8(min(uint32(gf+0.5), 255))
					b8 := uint8(min(uint32(bf+0.5), 255))
					a8 := uint8(min(uint32(af+0.5), 255))
					if blend == BlendNormal && cov == 255 && a8 == 255 {
						binary.LittleEndian.PutUint32(dRow[(x-origin.X)*4:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
						continue
					}
					blendPixelRGBA8(dRow[(x-origin.X)*4:], r8, g8, b8, a8, cov, blend)
				}
			}
			for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
				dy := y - origin.Y
				dRow := target.Data[dy*target.Stride:]
				mRow := (y - tileRect.Min.Y) * tw
				py := float64(y) + 0.5
				uRow := (m1*py+m2-img.dstRect.Min.X)*sxToPix + 0.5*dux
				vRow := (m4*py+m5-img.dstRect.Min.Y)*syToPix + 0.5*dvx
				xStart, xEnd := affineRowRange(uRow, dux, 0, srcWf, clipRect.Min.X, clipRect.Max.X)
				xStart, xEnd = affineRowRange(vRow, dvx, 0, srcHf, xStart, xEnd)
				if xStart >= xEnd {
					continue
				}
				xStart = max(clipRect.Min.X, xStart-1)
				xEnd = min(clipRect.Max.X, xEnd+1)
				inStart, inEnd := xEnd, xEnd
				var uFix, vFix int64
				if canDDA {
					s0, e0 := affineRowRange(uRow, dux, 0.502, uInHi, xStart, xEnd)
					s0, e0 = affineRowRange(vRow, dvx, 0.502, vInHi, s0, e0)
					if s0 < e0 {
						uf0 := fastRoundInt64((uRow + float64(s0)*dux - 0.5) * 65536.0)
						vf0 := fastRoundInt64((vRow + float64(s0)*dvx - 0.5) * 65536.0)
						span := int64(e0 - s0 - 1)
						ufE := uf0 + span*duFix
						vfE := vf0 + span*dvFix
						if uf0 >= 0 && uf0 < maxUFix && ufE >= 0 && ufE < maxUFix && vf0 >= 0 && vf0 < maxVFix && vfE >= 0 && vfE < maxVFix {
							inStart, inEnd = s0, e0
							uFix, vFix = uf0, vf0
						}
					}
				}
				if xStart < inStart {
					sampleEdge(dRow, mRow, uRow, vRow, xStart, inStart)
				}
				if inStart < inEnd {
					if fastOpaqueInner {
						do := (inStart - origin.X) * 4
						simdSampleAffineBilinearRGBA8(dRow[do:], sData, sStride, uFix, vFix, duFix, dvFix, inEnd-inStart, true)
					} else if blend == BlendNormal && inEnd-inStart >= 4 {
						opByte := uint32(fastRoundInt64(float64(opacity) * 255.0))
						if opByte > 0 {
							count := inEnd - inStart
							do := (inStart - origin.X) * 4
							curU, curV := uFix, vFix
							for done := 0; done < count; done += tileSize {
								chunk := min(tileSize, count-done)
								simdSampleAffineBilinearRGBA8(sampleTmp[:chunk*4], sData, sStride, curU, curV, duFix, dvFix, chunk, src.Opaque)
								var segMask []byte
								if clipMask != nil {
									mo := mRow + (inStart + done - tileRect.Min.X)
									segMask = clipMask[mo : mo+chunk]
								}
								blitRGBA8RowNormalClipped(dRow[do+done*4:], sampleTmp[:chunk*4], segMask, chunk, opByte, src.Opaque)
								curU += int64(chunk) * duFix
								curV += int64(chunk) * dvFix
							}
						}
					} else {
						for x := inStart; x < inEnd; x++ {
							uf, vf := uFix, vFix
							uFix += duFix
							vFix += dvFix
							cov := uint8(255)
							if clipMask != nil {
								cov = clipMask[mRow+(x-tileRect.Min.X)]
								if cov == 0 {
									continue
								}
							}
							ix0 := int(uf >> 16)
							iy0 := int(vf >> 16)
							tx := uint32((uf >> 5) & 2047)
							ty := uint32((vf >> 5) & 2047)
							ux := 2048 - tx
							uy := 2048 - ty
							w00, w10, w01, w11 := ux*uy, tx*uy, ux*ty, tx*ty
							r0 := sData[iy0*sStride+ix0*4:]
							r1 := sData[(iy0+1)*sStride+ix0*4:]
							av := uint32(r0[3])*w00 + uint32(r0[7])*w10 + uint32(r1[3])*w01 + uint32(r1[7])*w11
							var a8 uint8
							if op16 >= 65536 {
								a8 = uint8((av + (1 << 21)) >> 22)
							} else {
								a8 = uint8((uint64((av+(1<<13))>>14)*uint64(op16) + (1 << 23)) >> 24)
							}
							if a8 == 0 && blend == BlendNormal {
								continue
							}
							rv := uint32(r0[0])*w00 + uint32(r0[4])*w10 + uint32(r1[0])*w01 + uint32(r1[4])*w11
							gv := uint32(r0[1])*w00 + uint32(r0[5])*w10 + uint32(r1[1])*w01 + uint32(r1[5])*w11
							bv := uint32(r0[2])*w00 + uint32(r0[6])*w10 + uint32(r1[2])*w01 + uint32(r1[6])*w11
							var r8, g8, b8 uint8
							if op16 >= 65536 {
								r8 = uint8((rv + (1 << 21)) >> 22)
								g8 = uint8((gv + (1 << 21)) >> 22)
								b8 = uint8((bv + (1 << 21)) >> 22)
							} else {
								op64 := uint64(op16)
								r8 = uint8((uint64((rv+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
								g8 = uint8((uint64((gv+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
								b8 = uint8((uint64((bv+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
							}
							if blend == BlendNormal && cov == 255 && a8 == 255 {
								binary.LittleEndian.PutUint32(dRow[(x-origin.X)*4:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
								continue
							}
							blendPixelRGBA8(dRow[(x-origin.X)*4:], r8, g8, b8, a8, cov, blend)
						}
					}
				}
				if inEnd < xEnd {
					sampleEdge(dRow, mRow, uRow, vRow, inEnd, xEnd)
				}
			}
			return
		}
		for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
			dy := y - origin.Y
			mRow := (y - tileRect.Min.Y) * tw
			py := float64(y) + 0.5
			uRow := (m1*py+m2-img.dstRect.Min.X)*sxToPix + 0.5*dux
			vRow := (m4*py+m5-img.dstRect.Min.Y)*syToPix + 0.5*dvx
			for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
				fxIdx := float64(x)
				cu := uRow + fxIdx*dux
				cv := vRow + fxIdx*dvx
				if cu < 0 || cu > srcWf || cv < 0 || cv > srcHf {
					continue
				}
				cov := uint8(255)
				if clipMask != nil {
					cov = clipMask[mRow+(x-tileRect.Min.X)]
					if cov == 0 {
						continue
					}
				}
				pm := sampleSurfacePremul(src, cu, cv, img.filter, SpreadPad, scaleX, scaleY)
				if img.opacity < 1 {
					pm.R *= img.opacity
					pm.G *= img.opacity
					pm.B *= img.opacity
					pm.A *= img.opacity
				}
				if ks != nil {
					writeKnockoutPremulPixel(ks, target, x-origin.X, dy, pm, src.Space, float32(cov)*inv255, blend)
					continue
				}
				if tr != nil {
					tr.record(x, y, float32(cov)*inv255)
				}
				if pm.A <= 1e-6 && blend == BlendNormal {
					continue
				}
				if trackAlpha && pm.A > 0 {
					ng.recordAlpha(x, y, pm.A*float32(cov)*inv255)
				}
				writeBlendedPremulPixelInSpace(target, x-origin.X, dy, pm, src.Space, cov, blend)
			}
		}
		return
	}
	m0, m1, m2 := img.invMatrix[0], img.invMatrix[1], img.invMatrix[2]
	m3, m4, m5 := img.invMatrix[3], img.invMatrix[4], img.invMatrix[5]
	m6, m7, m8 := img.invMatrix[6], img.invMatrix[7], img.invMatrix[8]
	scaleX, scaleY := perspectiveAreaScale(img.invMatrix, clipRect, img.dstRect, sxToPix, syToPix)
	perspFilter := img.filter
	if perspFilter == FilterAuto && scaleX <= 1.5 && scaleY <= 1.5 {
		perspFilter = FilterBilinear
	}
	if src.Format == PixelRGBA8Premul && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() && src.Space.IsSRGB() && ks == nil && tr == nil && !trackAlpha && perspFilter == FilterBilinear && src.Width > 1 && src.Height > 1 {
		wMax, hMax := src.Width-1, src.Height-1
		sData, sStride := src.Data, src.Stride
		opacity := img.opacity
		op16 := uint32(65536)
		if opacity < 1 {
			op16 = uint32(math.Round(float64(opacity) * 65536.0))
		}
		minX, maxX := img.dstRect.Min.X, img.dstRect.Max.X
		minY, maxY := img.dstRect.Min.Y, img.dstRect.Max.Y
		px0 := float64(clipRect.Min.X) + 0.5
		for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
			dy := y - origin.Y
			dRow := target.Data[dy*target.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			py := float64(y) + 0.5
			hx := m0*px0 + m1*py + m2
			hy := m3*px0 + m4*py + m5
			hw := m6*px0 + m7*py + m8
			for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
				cx, cy, cw := hx, hy, hw
				hx += m0
				hy += m3
				hw += m6
				if math.Abs(cw) <= 1e-12 {
					continue
				}
				invW := 1.0 / cw
				lx := cx * invW
				ly := cy * invW
				if lx < minX || lx > maxX || ly < minY || ly > maxY {
					continue
				}
				cov := uint8(255)
				if clipMask != nil {
					cov = clipMask[mRow+(x-tileRect.Min.X)]
					if cov == 0 {
						continue
					}
				}
				fx := (lx-minX)*sxToPix - 0.5
				fy := (ly-minY)*syToPix - 0.5
				ix := int(math.Floor(fx))
				iy := int(math.Floor(fy))
				tx := uint32(fastRoundInt64((fx - float64(ix)) * 2048.0))
				ty := uint32(fastRoundInt64((fy - float64(iy)) * 2048.0))
				if tx > 2048 {
					tx = 2048
				}
				if ty > 2048 {
					ty = 2048
				}
				ux := 2048 - tx
				uy := 2048 - ty
				w00, w10, w01, w11 := ux*uy, tx*uy, ux*ty, tx*ty
				ix0 := min(max(ix, 0), wMax)
				ix1 := min(max(ix+1, 0), wMax)
				iy0 := min(max(iy, 0), hMax)
				iy1 := min(max(iy+1, 0), hMax)
				r0 := sData[iy0*sStride:]
				r1 := sData[iy1*sStride:]
				o0, o1 := ix0*4, ix1*4
				av := uint32(r0[o0+3])*w00 + uint32(r0[o1+3])*w10 + uint32(r1[o0+3])*w01 + uint32(r1[o1+3])*w11
				var a8 uint8
				if op16 >= 65536 {
					a8 = uint8((av + (1 << 21)) >> 22)
				} else {
					a8 = uint8((uint64((av+(1<<13))>>14)*uint64(op16) + (1 << 23)) >> 24)
				}
				if a8 == 0 && blend == BlendNormal {
					continue
				}
				rv := uint32(r0[o0])*w00 + uint32(r0[o1])*w10 + uint32(r1[o0])*w01 + uint32(r1[o1])*w11
				gv := uint32(r0[o0+1])*w00 + uint32(r0[o1+1])*w10 + uint32(r1[o0+1])*w01 + uint32(r1[o1+1])*w11
				bv := uint32(r0[o0+2])*w00 + uint32(r0[o1+2])*w10 + uint32(r1[o0+2])*w01 + uint32(r1[o1+2])*w11
				var r8, g8, b8 uint8
				if op16 >= 65536 {
					r8 = uint8((rv + (1 << 21)) >> 22)
					g8 = uint8((gv + (1 << 21)) >> 22)
					b8 = uint8((bv + (1 << 21)) >> 22)
				} else {
					op64 := uint64(op16)
					r8 = uint8((uint64((rv+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
					g8 = uint8((uint64((gv+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
					b8 = uint8((uint64((bv+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
				}
				if blend == BlendNormal && cov == 255 && a8 == 255 {
					binary.LittleEndian.PutUint32(dRow[(x-origin.X)*4:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
					continue
				}
				blendPixelRGBA8(dRow[(x-origin.X)*4:], r8, g8, b8, a8, cov, blend)
			}
		}
		return
	}
	px0 := float64(clipRect.Min.X) + 0.5
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		dy := y - origin.Y
		mRow := (y - tileRect.Min.Y) * tw
		py := float64(y) + 0.5
		hx := m0*px0 + m1*py + m2
		hy := m3*px0 + m4*py + m5
		hw := m6*px0 + m7*py + m8
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			cx, cy, cw := hx, hy, hw
			hx += m0
			hy += m3
			hw += m6
			cov := uint8(255)
			if clipMask != nil {
				cov = clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
			}
			if math.Abs(cw) <= 1e-12 {
				continue
			}
			invW := 1.0 / cw
			lx, ly := cx*invW, cy*invW
			if lx < img.dstRect.Min.X || lx > img.dstRect.Max.X || ly < img.dstRect.Min.Y || ly > img.dstRect.Max.Y {
				continue
			}
			u := (lx - img.dstRect.Min.X) * sxToPix
			v := (ly - img.dstRect.Min.Y) * syToPix
			psx, psy := scaleX, scaleY
			if img.filter == FilterAuto {
				absInvW := math.Abs(invW)
				psx = math.Hypot(m0-m6*lx, m1-m7*lx) * absInvW * sxToPix
				psy = math.Hypot(m3-m6*ly, m4-m7*ly) * absInvW * syToPix
			}
			pm := sampleSurfacePremul(src, u, v, img.filter, SpreadPad, psx, psy)
			if img.opacity < 1 {
				pm.R *= img.opacity
				pm.G *= img.opacity
				pm.B *= img.opacity
				pm.A *= img.opacity
			}
			if ks != nil {
				writeKnockoutPremulPixel(ks, target, x-origin.X, dy, pm, src.Space, float32(cov)*inv255, blend)
				continue
			}
			if tr != nil {
				tr.record(x, y, float32(cov)*inv255)
			}
			if pm.A <= 1e-6 && blend == BlendNormal {
				continue
			}
			if trackAlpha && pm.A > 0 {
				ng.recordAlpha(x, y, pm.A*float32(cov)*inv255)
			}
			writeBlendedPremulPixelInSpace(target, x-origin.X, dy, pm, src.Space, cov, blend)
		}
	}
}

// drawTransformedMask 将Alpha掩码着色并合成至目标表面，轴对齐纯色Alpha8优先走可分离快路径，渐变着色接入预编译LUT查表
// 入参: cmd 掩码热头, img 图像冷数据, arena 冷数据仓库, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 裁剪掩码, ks 可选挖空状态, ng 可选非隔离透明组, tr 可选形状跟踪器, opts 渲染选项
func drawTransformedMask(cmd *compiledOp, img *compiledImageData, arena *compiledOpArena, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, ks *knockoutState, ng *nonIsolatedGroup, tr *shapeTracker, opts RenderOptions) {
	mask := img.surface
	dstW, dstH := img.dstRect.Width(), img.dstRect.Height()
	if dstW <= 0 || dstH <= 0 {
		return
	}
	solid := cmd.paintIdx < 0
	solidCol := cmd.solidColor
	toneMap := opts.HDRPeakNits > 0 && target.Format != PixelRGBA32FPremul
	if solid && toneMap {
		solidCol = ToneMapHDR(solidCol, opts.HDRPeakNits)
	}
	trackAlpha := ng != nil && len(ng.alpha) > 0
	if ks == nil && tr == nil && !trackAlpha && solid && drawAxisAlignedMask(img, cmd.blend, target, origin, tileRect, clipRect, clipMask, solidCol) {
		return
	}
	sxToPix := float64(mask.Width) / dstW
	syToPix := float64(mask.Height) / dstH
	scaleX := math.Hypot(img.invMatrix[0], img.invMatrix[3]) * sxToPix
	scaleY := math.Hypot(img.invMatrix[1], img.invMatrix[4]) * syToPix
	tw := tileRect.Dx()
	blend := cmd.blend
	maskAffine := img.invMatrix.IsAffine()
	mm0, mm1, mm2, mm3, mm4, mm5 := img.invMatrix[0], img.invMatrix[1], img.invMatrix[2], img.invMatrix[3], img.invMatrix[4], img.invMatrix[5]
	dux := mm0 * sxToPix
	dvx := mm3 * syToPix
	maskWf, maskHf := float64(mask.Width), float64(mask.Height)
	if !solid && ks == nil && tr == nil && !trackAlpha && cmd.flags&opFlagHasPaintInv != 0 && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() {
		pd := &arena.paints[cmd.paintIdx]
		if pd.gradLUT != nil {
			pAffine := pd.paintInv.IsAffine()
			pm0, pm1, pm2, pm3, pm4, pm5 := pd.paintInv[0], pd.paintInv[1], pd.paintInv[2], pd.paintInv[3], pd.paintInv[4], pd.paintInv[5]
			normalBlend := blend == BlendNormal
			gradHasBg := cmd.flags&opFlagGradHasBg != 0
			for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
				dy := y - origin.Y
				dRow := target.Data[dy*target.Stride:]
				mRow := (y - tileRect.Min.Y) * tw
				py := float64(y) + 0.5
				px0 := float64(clipRect.Min.X) + 0.5
				mu := (mm0*px0 + mm1*py + mm2 - img.dstRect.Min.X) * sxToPix
				mv := (mm3*px0 + mm4*py + mm5 - img.dstRect.Min.Y) * syToPix
				plx := pm0*px0 + pm1*py + pm2
				ply := pm3*px0 + pm4*py + pm5
				for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
					curU, curV := mu, mv
					mu += dux
					mv += dvx
					curPLX, curPLY := plx, ply
					plx += pm0
					ply += pm3
					cov := uint8(255)
					if clipMask != nil {
						cov = clipMask[mRow+(x-tileRect.Min.X)]
						if cov == 0 {
							continue
						}
					}
					if !maskAffine {
						lp := img.invMatrix.TransformPoint(Point{X: float64(x) + 0.5, Y: py})
						curU = (lp.X - img.dstRect.Min.X) * sxToPix
						curV = (lp.Y - img.dstRect.Min.Y) * syToPix
					}
					if curU < 0 || curU > maskWf || curV < 0 || curV > maskHf {
						continue
					}
					mpm := sampleSurfacePremul(mask, curU, curV, img.filter, SpreadPad, scaleX, scaleY)
					mAlpha := clampByte(float64(mpm.A) * float64(cov))
					if mAlpha == 0 {
						continue
					}
					var gp Point
					if pAffine {
						gp = Point{X: curPLX, Y: curPLY}
					} else {
						gp = pd.paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: py})
					}
					px, ok := evalGradientLUTAt(pd.paint.Kind, pd.paint.Gradient, pd.gradLUT, pd.gradBgPx, gradHasBg, gp)
					if !ok {
						continue
					}
					a := uint8(px >> 24)
					if a == 0 && normalBlend {
						continue
					}
					off := (x - origin.X) * 4
					if normalBlend && mAlpha == 255 && a == 255 {
						binary.LittleEndian.PutUint32(dRow[off:], px)
					} else {
						blendPixelRGBA8(dRow[off:], uint8(px), uint8(px>>8), uint8(px>>16), a, mAlpha, blend)
					}
				}
			}
			return
		}
	}
	pe := initPaintSpanEval(cmd, arena, toneMap, opts.HDRPeakNits)
	if !pe.valid && ks == nil && tr == nil && blend == BlendNormal {
		return
	}
	const inv255 = float32(1.0 / 255.0)
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		dy := y - origin.Y
		mRow := (y - tileRect.Min.Y) * tw
		py := float64(y) + 0.5
		px0 := float64(clipRect.Min.X) + 0.5
		mu := (mm0*px0 + mm1*py + mm2 - img.dstRect.Min.X) * sxToPix
		mv := (mm3*px0 + mm4*py + mm5 - img.dstRect.Min.Y) * syToPix
		row := pe.beginRow(y, clipRect.Min.X)
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			curU, curV := mu, mv
			mu += dux
			mv += dvx
			curX, curY, curTX, curTY := row.advance()
			cov := uint8(255)
			if clipMask != nil {
				cov = clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
			}
			if !maskAffine {
				lp := img.invMatrix.TransformPoint(Point{X: float64(x) + 0.5, Y: py})
				curU = (lp.X - img.dstRect.Min.X) * sxToPix
				curV = (lp.Y - img.dstRect.Min.Y) * syToPix
			}
			if curU < 0 || curU > maskWf || curV < 0 || curV > maskHf {
				continue
			}
			mpm := sampleSurfacePremul(mask, curU, curV, img.filter, SpreadPad, scaleX, scaleY)
			mAlpha := clampByte(float64(mpm.A) * float64(cov))
			if mAlpha == 0 {
				continue
			}
			cpm, srcSpace, ok := pe.evalPremul(x, y, curX, curY, curTX, curTY)
			if ks != nil {
				if !ok {
					cpm = Transparent
				}
				writeKnockoutPremulPixel(ks, target, x-origin.X, dy, cpm, srcSpace, float32(mAlpha)*inv255, blend)
				continue
			}
			if tr != nil {
				tr.record(x, y, float32(mAlpha)*inv255)
			}
			if !ok || (cpm.A <= 0 && blend == BlendNormal) {
				continue
			}
			if trackAlpha && cpm.A > 0 {
				ng.recordAlpha(x, y, cpm.A*float32(mAlpha)*inv255)
			}
			writeBlendedPremulPixelInSpace(target, x-origin.X, dy, cpm, srcSpace, mAlpha, blend)
		}
	}
}

// writeBlendedPremulPixelInSpace 将指定源色彩空间的预乘浮点颜色与覆盖率合成至任意目标表面
// 入参: dst 目标表面, x X坐标, y Y坐标, pm 预乘颜色, srcSpace 源色彩空间, cov 覆盖率, mode 混合模式
func writeBlendedPremulPixelInSpace(dst *Surface, x, y int, pm Color, srcSpace ColorSpace, cov uint8, mode BlendMode) {
	if cov == 0 {
		return
	}
	if dst.Format == PixelRGBA8Premul && dst.Space.IsSRGB() && srcSpace.IsSRGB() {
		o := y*dst.Stride + x*4
		blendPixelRGBA8(
			dst.Data[o:],
			clampByte(float64(pm.R)*255.0),
			clampByte(float64(pm.G)*255.0),
			clampByte(float64(pm.B)*255.0),
			clampByte(float64(pm.A)*255.0),
			cov,
			mode,
		)
		return
	}
	cur := dst.PixelPremulAt(x, y)
	if cov < 255 {
		f := float32(cov) / 255.0
		if !blendPreservesZeroSrc(mode) {
			dst.setPixelPremulRaw(x, y, blendPremulInSpaceCov(pm, cur, srcSpace, dst.Space, f, mode))
			return
		}
		pm.R *= f
		pm.G *= f
		pm.B *= f
		pm.A *= f
	}
	dst.setPixelPremulRaw(x, y, blendPremulInSpace(pm, cur, srcSpace, dst.Space, mode))
}

// blendPremulInSpaceCov 按几何覆盖率在工作色彩空间中对底色与混合结果做线性插值
// 入参: src 源空间预乘色, dst 目标空间预乘底色, srcSpace 源色彩空间, dstSpace 目标色彩空间, cov 归一化覆盖率(0,1), mode 混合模式
// 返回: Color 目标空间预乘结果
func blendPremulInSpaceCov(src, dst Color, srcSpace, dstSpace ColorSpace, cov float32, mode BlendMode) Color {
	inv := 1 - cov
	if dstSpace.IsSRGB() {
		srcWork := src
		if !srcSpace.IsSRGB() {
			srcWork = premulConvertSpace(premulConvertSpace(src, srcSpace, true), SRGB(), false)
		}
		out := BlendPremul(srcWork, dst, mode)
		return Color{R: dst.R*inv + out.R*cov, G: dst.G*inv + out.G*cov, B: dst.B*inv + out.B*cov, A: dst.A*inv + out.A*cov}
	}
	if dstSpace.IsLinear() {
		srcLin := premulConvertSpace(src, srcSpace, true)
		out := BlendPremul(srcLin, dst, mode)
		return Color{R: dst.R*inv + out.R*cov, G: dst.G*inv + out.G*cov, B: dst.B*inv + out.B*cov, A: dst.A*inv + out.A*cov}
	}
	srcLin := premulConvertSpace(src, srcSpace, true)
	dstLin := premulConvertSpace(dst, dstSpace, true)
	outLin := BlendPremul(srcLin, dstLin, mode)
	mixed := Color{R: dstLin.R*inv + outLin.R*cov, G: dstLin.G*inv + outLin.G*cov, B: dstLin.B*inv + outLin.B*cov, A: dstLin.A*inv + outLin.A*cov}
	return premulConvertSpace(mixed, dstSpace, false)
}

// blendPremulInSpace 在源与目标色彩空间之间执行sRGB、线性、Gamma、广色域/HDR或自定义ColorTransform预乘混合
// 入参: src 源空间预乘色, dst 目标空间预乘底色, srcSpace 源色彩空间, dstSpace 目标色彩空间, mode 混合模式
// 返回: Color 目标空间预乘结果
func blendPremulInSpace(src, dst Color, srcSpace, dstSpace ColorSpace, mode BlendMode) Color {
	if dstSpace.IsSRGB() {
		if srcSpace.IsSRGB() {
			return BlendPremul(src, dst, mode)
		}
		srcSRGB := premulConvertSpace(premulConvertSpace(src, srcSpace, true), SRGB(), false)
		return BlendPremul(srcSRGB, dst, mode)
	}
	if dstSpace.IsLinear() {
		srcLin := premulConvertSpace(src, srcSpace, true)
		return BlendPremul(srcLin, dst, mode)
	}
	srcLin := premulConvertSpace(src, srcSpace, true)
	dstLin := premulConvertSpace(dst, dstSpace, true)
	return premulConvertSpace(BlendPremul(srcLin, dstLin, mode), dstSpace, false)
}

// encodeColorForSpace 将sRGB背景色编码到目标色彩空间
// 入参: c sRGB非预乘颜色, dstSpace 目标色彩空间
// 返回: Color 目标空间编码颜色
func encodeColorForSpace(c Color, dstSpace ColorSpace) Color {
	if dstSpace.IsSRGB() {
		return c
	}
	return dstSpace.FromLinear(SRGB().ToLinear(c))
}

// premulConvertSpace 在预乘表示与指定色彩空间的线性或编码域之间执行安全转换（sRGB走LUT快速通道）
// 入参: pm 预乘颜色, space 色彩空间, toLinear true表示解码到线性空间, false表示从线性空间编码
// 返回: Color 转换后的预乘颜色
func premulConvertSpace(pm Color, space ColorSpace, toLinear bool) Color {
	if pm.A <= 1e-6 {
		return Transparent
	}
	if space.IsLinear() {
		return pm
	}
	inv := 1 / pm.A
	if space.IsSRGB() {
		a := clampUnit32(pm.A)
		if toLinear {
			return Color{
				R: srgbToLinearFast(pm.R*inv) * a,
				G: srgbToLinearFast(pm.G*inv) * a,
				B: srgbToLinearFast(pm.B*inv) * a,
				A: a,
			}
		}
		return Color{
			R: linearToSRGBFast(pm.R*inv) * a,
			G: linearToSRGBFast(pm.G*inv) * a,
			B: linearToSRGBFast(pm.B*inv) * a,
			A: a,
		}
	}
	straight := Color{R: pm.R * inv, G: pm.G * inv, B: pm.B * inv, A: pm.A}
	if toLinear {
		return space.ToLinear(straight).Premul()
	}
	return space.FromLinear(straight).Premul()
}

// clearSurfaceRegion 仅清空表面指定视口矩形内的像素并按目标色彩空间编码背景色
// 入参: dst 目标表面, region 像素区域, c sRGB背景色
func clearSurfaceRegion(dst *Surface, region image.Rectangle, c Color) {
	clearSurfaceRegionEncoded(dst, region, encodeColorForSpace(c, dst.Space))
}

// clearSurfaceRegionEncoded 使用已编码至目标色彩空间的背景色高速清空指定像素区域
// 入参: dst 目标表面, region 像素区域, c 目标色彩空间背景色
func clearSurfaceRegionEncoded(dst *Surface, region image.Rectangle, c Color) {
	if region == image.Rect(0, 0, dst.Width, dst.Height) {
		dst.Clear(c)
		return
	}
	if dst.Format == PixelRGBA8Premul {
		rowBytes := region.Dx() * 4
		if rowBytes <= 0 {
			return
		}
		if c.A <= 0 {
			for y := region.Min.Y; y < region.Max.Y; y++ {
				o := y*dst.Stride + region.Min.X*4
				clear(dst.Data[o : o+rowBytes])
			}
			return
		}
		px := c.ToRGBA8()
		if px == (color.RGBA{R: 255, G: 255, B: 255, A: 255}) && rowBytes <= len(whiteRowTemplate) {
			tpl := whiteRowTemplate[:rowBytes]
			for y := region.Min.Y; y < region.Max.Y; y++ {
				o := y*dst.Stride + region.Min.X*4
				copy(dst.Data[o:o+rowBytes], tpl)
			}
			return
		}
		v := uint32(px.R) | uint32(px.G)<<8 | uint32(px.B)<<16 | uint32(px.A)<<24
		firstOff := region.Min.Y*dst.Stride + region.Min.X*4
		first := dst.Data[firstOff : firstOff+rowBytes]
		simdFillSolid32(first, v, region.Dx())
		for y := region.Min.Y + 1; y < region.Max.Y; y++ {
			o := y*dst.Stride + region.Min.X*4
			copy(dst.Data[o:o+rowBytes], first)
		}
		return
	}
	pm := c.Premul()
	for y := region.Min.Y; y < region.Max.Y; y++ {
		for x := region.Min.X; x < region.Max.X; x++ {
			dst.setPixelPremulRaw(x, y, pm)
		}
	}
}

// acquireTileWorkspace 从对象池借出单个Worker专用的瓦片工作区并准备解析光栅器
// 返回: *tileWorkspace 瓦片工作区
func acquireTileWorkspace() *tileWorkspace {
	ws := tileWorkspacePool.Get().(*tileWorkspace)
	if ws.ras == nil {
		ws.ras = acquireRasterizer(image.Rectangle{})
	}
	return ws
}

// releaseTileWorkspace 清理活跃光栅状态、L1字形缓存引用与过量局部缓冲后将瓦片工作区归还对象池
// 入参: ws 瓦片工作区
func releaseTileWorkspace(ws *tileWorkspace) {
	if ws == nil {
		return
	}
	if ws.glyphL1Used {
		clear(ws.glyphL1[:])
		ws.glyphL1Used = false
	}
	if ws.ras != nil {
		if ws.ras.dense && ws.ras.minY < ws.ras.maxY {
			ws.ras.clearDenseActive()
			ws.ras.minY = ws.ras.maxY
		}
		if cap(ws.ras.denseCells) > denseMaxPixels || cap(ws.ras.cells) > 8192 || cap(ws.ras.rowHead) > 2048 || cap(ws.ras.rowMinX) > 1024 {
			releaseRasterizer(ws.ras)
			ws.ras = nil
		}
	}
	for len(ws.rgbaFree) > 1 {
		n := len(ws.rgbaFree) - 1
		tileRGBAPool.Put(ws.rgbaFree[n])
		ws.rgbaFree[n] = nil
		ws.rgbaFree = ws.rgbaFree[:n]
	}
	for len(ws.alphaFree) > 1 {
		n := len(ws.alphaFree) - 1
		tileAlphaPool.Put(ws.alphaFree[n])
		ws.alphaFree[n] = nil
		ws.alphaFree = ws.alphaFree[:n]
	}
	for len(ws.floatFree) > 1 {
		n := len(ws.floatFree) - 1
		tileFloatPool.Put(ws.floatFree[n])
		ws.floatFree[n] = nil
		ws.floatFree = ws.floatFree[:n]
	}
	tileWorkspacePool.Put(ws)
}

// allocTileMask 从工作区本地栈、复用池或按需分配与瓦片同尺寸的Alpha8裁剪掩码缓冲
// 入参: b 预算跟踪器, ws 瓦片工作区, tileRect 瓦片矩形
// 返回: []byte 掩码缓冲, *tileAlphaBuf 若来自复用池则返回缓冲指针, int64 记账字节数, error 内存限额错误
func allocTileMask(b *budget, ws *tileWorkspace, tileRect image.Rectangle) ([]byte, *tileAlphaBuf, int64, error) {
	w, h := tileRect.Dx(), tileRect.Dy()
	if w <= 0 || h <= 0 {
		return nil, nil, 0, ErrInvalid
	}
	if int64(w) <= int64(tileSize*tileSize)/int64(h) {
		size := w * h
		var tb *tileAlphaBuf
		if ws != nil && len(ws.alphaFree) > 0 {
			n := len(ws.alphaFree) - 1
			tb = ws.alphaFree[n]
			ws.alphaFree[n] = nil
			ws.alphaFree = ws.alphaFree[:n]
		} else {
			tb = tileAlphaPool.Get().(*tileAlphaBuf)
		}
		buf := tb.data[:size]
		clear(buf)
		return buf, tb, 0, nil
	}
	mem, ok := checkedSurfaceMemBytes(w, h, PixelAlpha8)
	if !ok {
		return nil, nil, 0, ErrLimit
	}
	if err := b.addMemory(mem); err != nil {
		return nil, nil, 0, err
	}
	return make([]byte, int(mem)), nil, mem, nil
}

// releaseTileAlpha 将瓦片Alpha8掩码缓冲优先归还工作区本地栈或全局复用池
// 入参: ws 瓦片工作区, buf 掩码缓冲指针
func releaseTileAlpha(ws *tileWorkspace, buf *tileAlphaBuf) {
	if buf == nil {
		return
	}
	if ws != nil && len(ws.alphaFree) < 8 {
		ws.alphaFree = append(ws.alphaFree, buf)
		return
	}
	tileAlphaPool.Put(buf)
}

// allocTileOffscreen 从工作区本地栈、复用池或按需分配瓦片级离屏合成表面
// 入参: b 预算跟踪器, ws 瓦片工作区, tileRect 瓦片矩形, format 像素格式, space 色彩空间
// 返回: *Surface 离屏表面, *tileRGBABuf 若来自复用池则返回缓冲指针, int64 记账字节数, error 内存限额错误
func allocTileOffscreen(b *budget, ws *tileWorkspace, tileRect image.Rectangle, format PixelFormat, space ColorSpace) (*Surface, *tileRGBABuf, int64, error) {
	w, h := tileRect.Dx(), tileRect.Dy()
	if w <= 0 || h <= 0 {
		return nil, nil, 0, ErrInvalid
	}
	if format == PixelRGBA8Premul && int64(w) <= int64(tileSize*tileSize)/int64(h) {
		var tb *tileRGBABuf
		if ws != nil && len(ws.rgbaFree) > 0 {
			n := len(ws.rgbaFree) - 1
			tb = ws.rgbaFree[n]
			ws.rgbaFree[n] = nil
			ws.rgbaFree = ws.rgbaFree[:n]
		} else {
			tb = tileRGBAPool.Get().(*tileRGBABuf)
		}
		n := w * h * 4
		buf := tb.data[:n]
		clear(buf)
		tb.surf = Surface{Width: w, Height: h, Stride: w * 4, Channels: 4, Format: PixelRGBA8Premul, Space: space, Data: buf}
		return &tb.surf, tb, 0, nil
	}
	mem, ok := checkedSurfaceMemBytes(w, h, format)
	if !ok {
		return nil, nil, 0, ErrLimit
	}
	if err := b.addMemory(mem); err != nil {
		return nil, nil, 0, err
	}
	s, err := AcquireSurface(w, h, format, space)
	if err != nil {
		b.releaseMemory(mem)
		return nil, nil, 0, err
	}
	return s, nil, mem, nil
}

// releaseTileOffscreen 归还由allocTileOffscreen借出的瓦片离屏缓冲或池化大尺寸表面
// 入参: ws 瓦片工作区, surf 离屏表面指针, buf 瓦片固定缓冲指针
func releaseTileOffscreen(ws *tileWorkspace, surf *Surface, buf *tileRGBABuf) {
	if buf != nil {
		releaseTileRGBA(ws, buf)
		return
	}
	if surf != nil {
		surf.Release()
	}
}

// releaseTileRGBA 将瓦片RGBA8离屏缓冲优先归还工作区本地栈或全局复用池
// 入参: ws 瓦片工作区, buf 离屏缓冲指针
func releaseTileRGBA(ws *tileWorkspace, buf *tileRGBABuf) {
	if buf == nil {
		return
	}
	if ws != nil && len(ws.rgbaFree) < 16 {
		ws.rgbaFree = append(ws.rgbaFree, buf)
		return
	}
	tileRGBAPool.Put(buf)
}

// allocTileFloat 从工作区本地栈、复用池或按需分配瓦片级float32形状/透明累计缓冲
// 入参: b 预算跟踪器, ws 瓦片工作区, w 区域宽度, h 区域高度
// 返回: []float32 已清零缓冲切片, *tileFloatBuf 若来自复用池则返回缓冲指针, int64 记账字节数, error 内存限额错误
func allocTileFloat(b *budget, ws *tileWorkspace, w, h int) ([]float32, *tileFloatBuf, int64, error) {
	if w <= 0 || h <= 0 {
		return nil, nil, 0, ErrInvalid
	}
	if int64(w) <= int64(tileSize*tileSize)/int64(h) {
		n := w * h
		var tb *tileFloatBuf
		if ws != nil && len(ws.floatFree) > 0 {
			k := len(ws.floatFree) - 1
			tb = ws.floatFree[k]
			ws.floatFree[k] = nil
			ws.floatFree = ws.floatFree[:k]
		} else {
			tb = tileFloatPool.Get().(*tileFloatBuf)
		}
		buf := tb.data[:n]
		clear(buf)
		return buf, tb, 0, nil
	}
	mem, ok := checkedSurfaceMemBytes(w, h, PixelRGBA8Premul)
	if !ok {
		return nil, nil, 0, ErrLimit
	}
	if err := b.addMemory(mem); err != nil {
		return nil, nil, 0, err
	}
	return make([]float32, int(mem/4)), nil, mem, nil
}

// releaseTileFloat 清空内嵌指针引用并将瓦片float32缓冲优先归还工作区本地栈或全局复用池
// 入参: ws 瓦片工作区, buf float32缓冲指针
func releaseTileFloat(ws *tileWorkspace, buf *tileFloatBuf) {
	if buf == nil {
		return
	}
	buf.knockout = knockoutState{}
	buf.nonIso = nonIsolatedGroup{}
	buf.tracker = shapeTracker{}
	if ws != nil && len(ws.floatFree) < 16 {
		ws.floatFree = append(ws.floatFree, buf)
		return
	}
	tileFloatPool.Put(buf)
}

// releaseLayerBuffers 将瓦片图层借用的临时掩码、离屏与float32缓冲归还工作区并扣减内存记账
// 入参: b 预算跟踪器, ws 瓦片工作区, st 图层状态
func releaseLayerBuffers(b *budget, ws *tileWorkspace, st *tileLayerState) {
	if st.memBytes > 0 {
		b.releaseMemory(st.memBytes)
		st.memBytes = 0
	}
	if st.ownMaskBuf != nil {
		releaseTileAlpha(ws, st.ownMaskBuf)
		st.ownMaskBuf = nil
	}
	if st.ownOffBuf != nil || st.offscreen != nil {
		releaseTileOffscreen(ws, st.offscreen, st.ownOffBuf)
		st.ownOffBuf = nil
		st.offscreen = nil
	}
	if st.ownBackBuf != nil || st.ownBackSurf != nil {
		releaseTileOffscreen(ws, st.ownBackSurf, st.ownBackBuf)
		st.ownBackBuf = nil
		st.ownBackSurf = nil
	}
	if st.ownFilterSurf != nil {
		st.ownFilterSurf.Release()
		st.ownFilterSurf = nil
	}
	if st.ownKnockoutBuf != nil {
		releaseTileFloat(ws, st.ownKnockoutBuf)
		st.ownKnockoutBuf = nil
	}
	if st.ownAlphaBuf != nil {
		releaseTileFloat(ws, st.ownAlphaBuf)
		st.ownAlphaBuf = nil
	}
	if st.ownTrackerBuf != nil {
		releaseTileFloat(ws, st.ownTrackerBuf)
		st.ownTrackerBuf = nil
	}
}

// clampPixelCoord 将浮点像素坐标安全钳位至int区间防止超大坐标取整溢出
// 入参: v 浮点像素坐标
// 返回: int 安全整数像素坐标
func clampPixelCoord(v float64) int {
	const bound = 1e9
	if !(v > -bound) {
		return -1_000_000_000
	}
	if v >= bound {
		return 1_000_000_000
	}
	return int(v)
}

// rectToPixelBounds 将浮点包围盒保守向外取整为整数像素矩形
// 入参: r 浮点矩形
// 返回: image.Rectangle 整数像素矩形
func rectToPixelBounds(r Rect) image.Rectangle {
	if r.Empty() {
		return image.Rectangle{}
	}
	return image.Rect(
		clampPixelCoord(math.Floor(r.Min.X)),
		clampPixelCoord(math.Floor(r.Min.Y)),
		clampPixelCoord(math.Ceil(r.Max.X)),
		clampPixelCoord(math.Ceil(r.Max.Y)),
	)
}

// pathAxisAlignedPixelRect 检测变换后的路径是否为整数像素对齐的轴对齐矩形（命中时可无损跳过裁剪掩码）
// 入参: p 裁剪路径, m 变换矩阵
// 返回: image.Rectangle 整数像素矩形, bool 是否为整数像素对齐矩形
func pathAxisAlignedPixelRect(p Path, m Matrix) (image.Rectangle, bool) {
	rect, ok := pathRectTransformed(p, m)
	if !ok {
		return image.Rectangle{}, false
	}
	x0, y0 := math.Round(rect.Min.X), math.Round(rect.Min.Y)
	x1, y1 := math.Round(rect.Max.X), math.Round(rect.Max.Y)
	if math.Abs(rect.Min.X-x0) > 1e-4 || math.Abs(rect.Min.Y-y0) > 1e-4 || math.Abs(rect.Max.X-x1) > 1e-4 || math.Abs(rect.Max.Y-y1) > 1e-4 {
		return image.Rectangle{}, false
	}
	return image.Rect(clampPixelCoord(x0), clampPixelCoord(y0), clampPixelCoord(x1), clampPixelCoord(y1)), true
}

// Name 返回内置CPU引擎稳定标识
// 返回: string 引擎标识
func (CPUEngine) Name() string {
	return "cpu"
}

// Render 实现Engine接口，通过展平命令流、包围盒Tile Binning与多核Worker完成渲染
// 入参: ctx 取消上下文, scene 不可变场景, dst 目标表面, opts 渲染选项
// 返回: error 渲染或取消错误
func (CPUEngine) Render(ctx context.Context, scene *Scene, dst *Surface, opts RenderOptions) error {
	if !dst.valid() {
		return ErrInvalid
	}
	b := newBudget(ctx, opts.Limits)
	if err := b.checkContext(); err != nil {
		return err
	}
	region := image.Rect(0, 0, dst.Width, dst.Height)
	if opts.Region != nil {
		region = region.Intersect(*opts.Region)
	}
	if region.Empty() {
		return nil
	}
	if exceedsPixelLimit(region.Dx(), region.Dy(), b.limits.MaxPixels) {
		return ErrLimit
	}
	target := dst
	if !sameColorSpace(opts.ColorSpace, ColorSpace{}) && !sameColorSpace(opts.ColorSpace, dst.Space) {
		cp := *dst
		cp.Space = opts.ColorSpace
		target = &cp
	}
	fullRegion := region == image.Rect(0, 0, dst.Width, dst.Height)
	applyEmptyBackground := func(hasBg bool, bgEnc Color) {
		if !hasBg {
			return
		}
		clearSurfaceRegionEncoded(target, region, bgEnc)
		if fullRegion {
			dst.Opaque = colorOpaqueForFormat(bgEnc, target.Format)
		} else if !colorOpaqueForFormat(bgEnc, target.Format) && target.Format != PixelGray1 && target.Format != PixelGray8 && target.Format != PixelGray16 {
			dst.Opaque = false
		}
	}
	frame, err := prepareRenderFrame(b, scene, region, target.Format, target.Space, opts, false)
	if err != nil {
		return err
	}
	defer frame.release()
	if len(frame.ops) == 0 {
		applyEmptyBackground(frame.hasBg, frame.bgEncoded)
		return nil
	}
	prevOpaque := dst.Opaque
	preserveOpaque := opsPreserveOpaque(frame.ops, &frame.arena)
	renderOpaque := preserveOpaque &&
		((frame.hasBg && colorOpaqueForFormat(frame.bgEncoded, target.Format)) || (!frame.hasBg && prevOpaque))
	if target == dst {
		if renderOpaque != dst.Opaque {
			cp := *dst
			cp.Opaque = renderOpaque
			target = &cp
		}
	} else {
		target.Opaque = renderOpaque
	}
	updateDstOpaque := func() {
		if target.Format == PixelGray1 || target.Format == PixelGray8 || target.Format == PixelGray16 {
			dst.Opaque = true
			return
		}
		if !preserveOpaque {
			dst.Opaque = false
			return
		}
		if fullRegion {
			bgOpaque := prevOpaque
			if frame.hasBg {
				bgOpaque = colorOpaqueForFormat(frame.bgEncoded, target.Format)
			}
			dst.Opaque = bgOpaque || opsHasFullOpaqueCover(frame.ops, &frame.arena, region, target.Format, target.Space, opts.HDRPeakNits)
			return
		}
		if frame.hasBg && !colorOpaqueForFormat(frame.bgEncoded, target.Format) && !opsHasFullOpaqueCover(frame.ops, &frame.arena, region, target.Format, target.Space, opts.HDRPeakNits) {
			dst.Opaque = false
		}
	}
	if frame.hasGlobalFilter || (region.Dx() <= tileSize && region.Dy() <= tileSize) {
		if frame.hasBg {
			clearSurfaceRegionEncoded(target, region, frame.bgEncoded)
		}
		ws := acquireTileWorkspace()
		err := renderTile(b, ws, frame.ops, &frame.arena, []tileOpSpan{{start: 0, end: len(frame.ops)}}, target, image.Point{}, region, region, -1, opts)
		releaseTileWorkspace(ws)
		if err != nil {
			return err
		}
		updateDstOpaque()
		return nil
	}
	workers := opts.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	cols := frame.cols
	totalTiles := cols * frame.rows
	frameCleared := false
	if frame.hasBg && fullRegion {
		needClear := 0
		for i := range totalTiles {
			if frame.coverStart[i] < 0 {
				needClear++
			}
		}
		if needClear*10 > totalTiles*6 {
			target.Clear(frame.bgEncoded)
			frameCleared = true
		}
	}
	var tileIndices []int
	useActiveOnly := !frame.hasBg || frameCleared
	if useActiveOnly {
		tileIndices = frame.tileIndices[:0]
		if cap(tileIndices) < totalTiles {
			tileIndices = make([]int, 0, totalTiles)
		}
		for i := range frame.bins {
			if len(frame.bins[i]) > 0 {
				tileIndices = append(tileIndices, i)
			}
		}
		frame.tileIndices = tileIndices
		if len(tileIndices) == 0 {
			updateDstOpaque()
			return nil
		}
	}
	taskCount := totalTiles
	if useActiveOnly {
		taskCount = len(tileIndices)
	}
	if workers > taskCount {
		workers = taskCount
	}
	execTile := func(ws *tileWorkspace, ti int) error {
		tx, ty := ti%cols, ti/cols
		tileRect := makeTileRect(region, tx, ty)
		if frame.hasBg && !frameCleared && frame.coverStart[ti] < 0 {
			clearSurfaceRegionEncoded(target, tileRect, frame.bgEncoded)
		}
		if len(frame.bins[ti]) == 0 {
			return nil
		}
		return renderTile(b, ws, frame.ops, &frame.arena, frame.bins[ti], target, image.Point{}, region, tileRect, ty, opts)
	}
	if workers <= 1 {
		ws := acquireTileWorkspace()
		defer releaseTileWorkspace(ws)
		for k := range taskCount {
			ti := k
			if useActiveOnly {
				ti = tileIndices[k]
			}
			if err := execTile(ws, ti); err != nil {
				return err
			}
		}
		updateDstOpaque()
		return nil
	}
	var nextTask atomic.Int32
	var firstErr error
	var errOnce sync.Once
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			ws := acquireTileWorkspace()
			defer releaseTileWorkspace(ws)
			for {
				idx := int(nextTask.Add(1) - 1)
				if idx >= taskCount || b.checkContext() != nil {
					return
				}
				ti := idx
				if useActiveOnly {
					ti = tileIndices[idx]
				}
				if err := execTile(ws, ti); err != nil {
					errOnce.Do(func() { firstErr = err })
					return
				}
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}
	if err := b.checkContext(); err != nil {
		return err
	}
	updateDstOpaque()
	return nil
}

// release 归还预编译图像计划自有的池化mipmap表面、清理引用并归还帧对象至池复用
func (f *preparedRenderFrame) release() {
	if f == nil {
		return
	}
	for i := range f.arena.paths {
		if f.arena.paths[i].flatPath != nil {
			releaseFlatPath(f.arena.paths[i].flatPath)
			f.arena.paths[i].flatPath = nil
		}
	}
	for i := range f.arena.layers {
		if f.arena.layers[i].clipFlat != nil {
			releaseFlatPath(f.arena.layers[i].clipFlat)
			f.arena.layers[i].clipFlat = nil
		}
	}
	for i := range f.arena.images {
		if f.arena.images[i].imgPlan != nil {
			f.arena.images[i].imgPlan.release()
			f.arena.images[i].imgPlan = nil
		}
	}
	for i := range f.arena.paints {
		if f.arena.paints[i].mesh != nil {
			f.arena.paints[i].mesh.release()
			f.arena.paints[i].mesh = nil
		}
	}
	for i, ps := range f.arena.patSurfaces {
		ps.Release()
		f.arena.patSurfaces[i] = nil
	}
	if cap(f.arena.patSurfaces) > 64 {
		f.arena.patSurfaces = nil
	} else {
		f.arena.patSurfaces = f.arena.patSurfaces[:0]
	}
	f.arena.gradLUTUsed = 0
	if len(f.arena.gradLUTPool) > 16 {
		clear(f.arena.gradLUTPool[16:])
		f.arena.gradLUTPool = f.arena.gradLUTPool[:16]
	}
	f.arena.opacityUsed = 0
	if len(f.arena.opacityChunks) > 8 {
		clear(f.arena.opacityChunks[8:])
		f.arena.opacityChunks = f.arena.opacityChunks[:8]
	}
	clear(f.gradEntries)
	if cap(f.gradEntries) > 64 {
		f.gradEntries = nil
	} else {
		f.gradEntries = f.gradEntries[:0]
	}
	if len(f.gradByPtr) > 64 {
		f.gradByPtr = nil
	} else if f.gradByPtr != nil {
		clear(f.gradByPtr)
	}
	if len(f.gradByHash) > 64 {
		f.gradByHash = nil
	} else if f.gradByHash != nil {
		clear(f.gradByHash)
	}
	clear(f.coldJobs)
	if cap(f.coldJobs) > 512 {
		f.coldJobs = nil
	} else {
		f.coldJobs = f.coldJobs[:0]
	}
	if cap(f.coldRefs) > 2048 {
		f.coldRefs = nil
	} else {
		f.coldRefs = f.coldRefs[:0]
	}
	if cap(f.coldBatches) > 256 {
		f.coldBatches = nil
	} else {
		f.coldBatches = f.coldBatches[:0]
	}
	if len(f.coldByKey) > 512 {
		f.coldByKey = nil
	} else if f.coldByKey != nil {
		clear(f.coldByKey)
	}
	if cap(f.ops) > 4096 {
		f.ops = nil
	} else {
		f.ops = f.ops[:0]
	}
	clear(f.arena.paths)
	if cap(f.arena.paths) > 2048 {
		f.arena.paths = nil
	} else {
		f.arena.paths = f.arena.paths[:0]
	}
	clear(f.arena.paints)
	if cap(f.arena.paints) > 1024 {
		f.arena.paints = nil
	} else {
		f.arena.paints = f.arena.paints[:0]
	}
	clear(f.arena.images)
	if cap(f.arena.images) > 512 {
		f.arena.images = nil
	} else {
		f.arena.images = f.arena.images[:0]
	}
	clear(f.arena.layers)
	if cap(f.arena.layers) > 512 {
		f.arena.layers = nil
	} else {
		f.arena.layers = f.arena.layers[:0]
	}
	if cap(f.arena.glyphs) > 2048 {
		f.arena.glyphs = nil
	} else {
		f.arena.glyphs = f.arena.glyphs[:0]
	}
	clear(f.arena.glyphPool)
	if cap(f.arena.glyphPool) > 4096 {
		f.arena.glyphPool = nil
	} else {
		f.arena.glyphPool = f.arena.glyphPool[:0]
	}
	if cap(f.arena.glyphTileIdx) > 1024 {
		f.arena.glyphTileIdx = nil
	} else {
		f.arena.glyphTileIdx = f.arena.glyphTileIdx[:0]
	}
	if cap(f.arena.glyphTileStart) > 8192 {
		f.arena.glyphTileStart = nil
	} else {
		f.arena.glyphTileStart = f.arena.glyphTileStart[:0]
	}
	if cap(f.arena.glyphTileEnd) > 8192 {
		f.arena.glyphTileEnd = nil
	} else {
		f.arena.glyphTileEnd = f.arena.glyphTileEnd[:0]
	}
	clear(f.bins)
	if cap(f.bins) > 2048 {
		f.bins = nil
	} else {
		f.bins = f.bins[:0]
	}
	if cap(f.flatBins) > 8192 {
		f.flatBins = nil
	} else {
		f.flatBins = f.flatBins[:0]
	}
	if cap(f.coverStart) > 2048 {
		f.coverStart = nil
	} else {
		f.coverStart = f.coverStart[:0]
	}
	if cap(f.binCounts) > 2048 {
		f.binCounts = nil
	} else {
		f.binCounts = f.binCounts[:0]
	}
	if cap(f.binItems) > 4096 {
		f.binItems = nil
	} else {
		f.binItems = f.binItems[:0]
	}
	clear(f.strokeJobs)
	if cap(f.strokeJobs) > 1024 {
		f.strokeJobs = nil
	} else {
		f.strokeJobs = f.strokeJobs[:0]
	}
	if cap(f.flatJobs) > 2048 {
		f.flatJobs = nil
	} else {
		f.flatJobs = f.flatJobs[:0]
	}
	if cap(f.tileIndices) > 2048 {
		f.tileIndices = nil
	} else {
		f.tileIndices = f.tileIndices[:0]
	}
	f.hasGlobalFilter = false
	f.isGray = false
	f.cols = 0
	f.rows = 0
	f.hasBg = false
	f.bgEncoded = Color{}
	renderFramePool.Put(f)
}

// allocOpacity 从帧级定长块Arena分配稳定地址的不透明度指针，消除子场景透明组小对象堆逃逸
// 入参: v 透明度值
// 返回: *float32 稳定地址不透明度指针
func (a *compiledOpArena) allocOpacity(v float32) *float32 {
	ci := a.opacityUsed >> 5
	off := a.opacityUsed & 31
	if ci >= len(a.opacityChunks) {
		a.opacityChunks = append(a.opacityChunks, new([32]float32))
	}
	a.opacityUsed++
	p := &a.opacityChunks[ci][off]
	*p = v
	return p
}

// allocGradLUT 从帧级Arena复用或分配一块1024级渐变查找表，消除帧内反复4KB堆分配
// 返回: *[1024]uint32 可写渐变查找表指针
func (a *compiledOpArena) allocGradLUT() *[1024]uint32 {
	if a.gradLUTUsed < len(a.gradLUTPool) {
		lut := a.gradLUTPool[a.gradLUTUsed]
		a.gradLUTUsed++
		return lut
	}
	lut := new([1024]uint32)
	a.gradLUTPool = append(a.gradLUTPool, lut)
	a.gradLUTUsed++
	return lut
}

// beginRow 初始化单条扫描行在起点(x0,y)处的仿射坐标与底纹周期回绕状态
// 入参: y 扫描行设备Y坐标, x0 起始设备X坐标
// 返回: paintRowState 行级步进状态
func (e *paintSpanEval) beginRow(y, x0 int) paintRowState {
	if !e.valid || !e.affine || e.kind == PaintSolid {
		return paintRowState{}
	}
	px0 := float64(x0) + 0.5
	py := float64(y) + 0.5
	lx := e.m0*px0 + e.m1*py + e.m2
	ly := e.m3*px0 + e.m4*py + e.m5
	if e.kind == PaintPattern {
		tx := math.Mod(lx-e.patTile.Min.X, e.xStep)
		if tx < 0 {
			tx += e.xStep
			if tx >= e.xStep {
				tx = 0
			}
		}
		ty := math.Mod(ly-e.patTile.Min.Y, e.yStep)
		if ty < 0 {
			ty += e.yStep
			if ty >= e.yStep {
				ty = 0
			}
		}
		return paintRowState{
			lx:        lx,
			ly:        ly,
			dx:        e.m0,
			dy:        e.m3,
			tx:        tx,
			ty:        ty,
			stepX:     e.patStepX,
			stepY:     e.patStepY,
			xStep:     e.xStep,
			yStep:     e.yStep,
			isPattern: true,
		}
	}
	return paintRowState{
		lx:         lx,
		ly:         ly,
		dx:         e.m0,
		dy:         e.m3,
		stepAffine: true,
	}
}

// evalPremul 在当前像素位置计算着色器的预乘浮点颜色与源色彩空间，消除Image与Pattern反预乘往返开销
// 入参: x 设备X, y 设备Y, curX 预推进局部X, curY 预推进局部Y, curTX 预推进底纹X, curTY 预推进底纹Y
// 返回: Color 预乘颜色, ColorSpace 源色彩空间, bool 是否命中有效着色区域
func (e *paintSpanEval) evalPremul(x, y int, curX, curY, curTX, curTY float64) (Color, ColorSpace, bool) {
	if !e.valid {
		return Transparent, SRGB(), false
	}
	switch e.kind {
	case PaintSolid:
		return e.solidPremul, SRGB(), true
	case PaintLinear, PaintRadial, PaintSweep:
		var lp Point
		if e.affine {
			lp = Point{X: curX, Y: curY}
		} else {
			lp = e.paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: float64(y) + 0.5})
		}
		col, ok := sampleGradientAt(e.kind, e.paint.Gradient, lp)
		if !ok {
			return Transparent, SRGB(), false
		}
		if e.toneMap {
			col = ToneMapHDR(col, e.hdrPeakNits)
		}
		return col.Premul(), SRGB(), true
	case PaintMesh:
		var lp Point
		if e.affine {
			lp = Point{X: curX, Y: curY}
		} else {
			lp = e.paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: float64(y) + 0.5})
		}
		col, ok := e.mesh.sample(lp)
		if !ok {
			return Transparent, SRGB(), false
		}
		if e.toneMap {
			col = ToneMapHDR(col, e.hdrPeakNits)
		}
		return col.Premul(), SRGB(), true
	case PaintImage:
		var u, v float64
		if e.affine {
			u, v = curX, curY
		} else {
			lp := e.paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: float64(y) + 0.5})
			u, v = lp.X, lp.Y
		}
		img := e.paint.Image
		pm := sampleSurfacePremul(img.Surface, u, v, img.Filter, img.Spread, e.scaleX, e.scaleY)
		if img.AlphaMask {
			a := pm.A * e.imgOpacity * e.imgMaskCol.A
			if a <= 0 {
				return Transparent, SRGB(), false
			}
			return Color{R: e.imgMaskCol.R * a, G: e.imgMaskCol.G * a, B: e.imgMaskCol.B * a, A: a}, SRGB(), true
		}
		if pm.A <= 1e-6 {
			return Transparent, SRGB(), false
		}
		if e.imgOpacity < 1 {
			pm.R *= e.imgOpacity
			pm.G *= e.imgOpacity
			pm.B *= e.imgOpacity
			pm.A *= e.imgOpacity
		}
		if e.toneMap {
			pm = applyPremulToneMap(pm, e.hdrPeakNits)
		}
		return pm, img.Surface.Space, true
	case PaintPattern:
		var tx, ty float64
		if e.affine {
			tx, ty = curTX, curTY
		} else {
			lp := e.paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: float64(y) + 0.5})
			tx = math.Mod(lp.X-e.patTile.Min.X, e.xStep)
			if tx < 0 {
				tx += e.xStep
				if tx >= e.xStep {
					tx = 0
				}
			}
			ty = math.Mod(lp.Y-e.patTile.Min.Y, e.yStep)
			if ty < 0 {
				ty += e.yStep
				if ty >= e.yStep {
					ty = 0
				}
			}
		}
		pm := sampleSurfacePremul(e.patSurf, tx*e.patUScale, ty*e.patVScale, e.paint.Pattern.Filter, e.patSpread, e.scaleX, e.scaleY)
		if pm.A <= 1e-6 {
			return Transparent, SRGB(), false
		}
		if e.toneMap {
			pm = applyPremulToneMap(pm, e.hdrPeakNits)
		}
		return pm, e.patSurf.Space, true
	case PaintShader:
		var lp Point
		if e.affine {
			lp = Point{X: curX, Y: curY}
		} else {
			lp = e.paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: float64(y) + 0.5})
		}
		c := e.paint.Shader.Sample(lp)
		if c.A <= 0 {
			return Transparent, SRGB(), false
		}
		if e.toneMap {
			c = ToneMapHDR(c, e.hdrPeakNits)
		}
		return c.Premul(), SRGB(), true
	default:
		return Transparent, SRGB(), false
	}
}

// advance 返回当前像素预计算坐标并将行游标推进一像素，底纹模式采用无除法增量回绕
// 返回: float64 当前局部X, float64 当前局部Y, float64 当前底纹周期X, float64 当前底纹周期Y
func (r *paintRowState) advance() (float64, float64, float64, float64) {
	if r.isPattern {
		tx, ty := r.tx, r.ty
		ntx := tx + r.stepX
		if ntx >= r.xStep {
			ntx -= r.xStep
		} else if ntx < 0 {
			ntx += r.xStep
			if ntx >= r.xStep {
				ntx = 0
			}
		}
		nty := ty + r.stepY
		if nty >= r.yStep {
			nty -= r.yStep
		} else if nty < 0 {
			nty += r.yStep
			if nty >= r.yStep {
				nty = 0
			}
		}
		r.tx, r.ty = ntx, nty
		return 0, 0, tx, ty
	}
	if r.stepAffine {
		lx, ly := r.lx, r.ly
		r.lx += r.dx
		r.ly += r.dy
		return lx, ly, 0, 0
	}
	return 0, 0, 0, 0
}

// lookupSoftMask 在瓦片工作区8槽LRU缓存中查询或渲染指定软蒙版表面
// 入参: b 预算跟踪器, mask 软蒙版配置, mat 图层矩阵, rect 目标像素区域
// 返回: *Surface 渲染后的软蒙版表面, error 渲染或内存限额错误
func (ws *tileWorkspace) lookupSoftMask(b *budget, mask *SoftMask, mat Matrix, rect image.Rectangle) (*Surface, error) {
	if mask == nil || rect.Empty() {
		return nil, nil
	}
	freeIdx := -1
	victimIdx := 0
	victimStamp := uint32(math.MaxUint32)
	for i := range softMaskLRUCap {
		e := &ws.maskCache[i]
		if !e.valid {
			if freeIdx < 0 {
				freeIdx = i
			}
			continue
		}
		if e.mat == mat && e.rect == rect &&
			e.mask.Scene == mask.Scene && e.mask.Surface == mask.Surface &&
			e.mask.Bounds == mask.Bounds && e.mask.Matrix == mask.Matrix &&
			e.mask.Backdrop == mask.Backdrop {
			ws.maskStamp++
			e.stamp = ws.maskStamp
			return e.surf, nil
		}
		if e.stamp < victimStamp {
			victimStamp = e.stamp
			victimIdx = i
		}
	}
	surf, ownBuf, memBytes, err := renderSoftMask(b, ws, mask, mat, rect)
	if err != nil {
		return nil, err
	}
	slotIdx := freeIdx
	if slotIdx < 0 {
		slotIdx = victimIdx
		old := &ws.maskCache[slotIdx]
		releaseTileOffscreen(ws, old.surf, old.ownBuf)
		if old.memBytes > 0 {
			b.releaseMemory(old.memBytes)
		}
		*old = softMaskCacheEntry{}
	}
	ws.maskStamp++
	ws.maskUsed |= 1 << uint(slotIdx)
	ws.maskCache[slotIdx] = softMaskCacheEntry{
		mask:     mask,
		mat:      mat,
		rect:     rect,
		surf:     surf,
		ownBuf:   ownBuf,
		memBytes: memBytes,
		stamp:    ws.maskStamp,
		valid:    true,
	}
	return surf, nil
}

// clearSoftMasks 按脏位图精确归还瓦片工作区LRU缓存中活跃的软蒙版离屏缓冲并扣减预算记账
// 入参: b 预算跟踪器
func (ws *tileWorkspace) clearSoftMasks(b *budget) {
	used := ws.maskUsed
	if used == 0 {
		return
	}
	for used != 0 {
		i := bits.TrailingZeros8(used)
		used &= used - 1
		e := &ws.maskCache[i]
		if !e.valid {
			continue
		}
		releaseTileOffscreen(ws, e.surf, e.ownBuf)
		if e.memBytes > 0 {
			b.releaseMemory(e.memBytes)
		}
		*e = softMaskCacheEntry{}
	}
	ws.maskUsed = 0
	ws.maskStamp = 0
}
