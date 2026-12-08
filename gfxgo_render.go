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
	"context"
	"encoding/binary"
	"image"
	"image/color"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
)

// tileSize 定义分块并发渲染的默认瓦片边长（128x128 RGBA8仅占64KB，常驻L2缓存）
const tileSize = 128

// RenderOptions 配置场景渲染变换、视口区域、背景色、色彩空间、并发度、曲线容差、HDR峰值亮度与资源上限
type RenderOptions struct {
	Transform   Matrix
	Region      *image.Rectangle
	Background  *Color
	ColorSpace  ColorSpace
	Workers     int
	Tolerance   float64
	HDRPeakNits float64
	Limits      Limits
}

// Engine 定义可插拔图形执行后端Interface（内置CPU分块引擎，支持扩展GPU后端）
type Engine interface {
	Name() string
	Render(ctx context.Context, scene *Scene, dst *Surface, opts RenderOptions) error
}

// CPUEngine 提供零依赖、多核Tile分块并发、解析面积抗锯齿的高性能CPU光栅执行后端
type CPUEngine struct{}

// compiledOp 保存展平子场景与变换后的设备空间光栅命令，供多线程Tile Binning只读共享
type compiledOp struct {
	op            sceneOp
	pairIdx       int
	bounds        Rect
	pxBounds      image.Rectangle
	path          Path
	rule          FillRule
	paint         Paint
	mesh          *meshBVH
	gradLUT       *[1024]uint32
	gradBgPx      uint32
	gradHasBg     bool
	gradOpaque    bool
	patternSurf   *Surface
	patternTile   Rect
	matrix        Matrix
	paintInv      Matrix
	hasPaintInv   bool
	invMatrix     Matrix
	hasInv        bool
	surface       *Surface
	dstRect       Rect
	filter        FilterMode
	opacity       float32
	blend         BlendMode
	needsBackdrop bool
	layer         LayerSpec
	solidRect     Rect
	isRect        bool
	imgPlan       *compiledImagePlan
}

// patternCacheKey 标识单帧渲染期间可复用的预编译底纹瓷砖规格
type patternCacheKey struct {
	sceneID uint64
	bounds  Rect
	xStep   float64
	yStep   float64
	w       int
	h       int
}

// compiledPattern 保存帧内缓存的预渲染底纹表面及逻辑瓷砖框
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

// tileLayerState 保存瓦片渲染执行时的单层裁剪与离屏合成状态
type tileLayerState struct {
	spec            LayerSpec
	matrix          Matrix
	clipRect        image.Rectangle
	offRect         image.Rectangle
	prevMask        []byte
	layerMask       []byte
	ownMaskBuf      *tileAlphaBuf
	offscreen       *Surface
	ownOffBuf       *tileRGBABuf
	ownBackBuf      *tileRGBABuf
	memBytes        int64
	prevTarget      *Surface
	prevOrigin      image.Point
	knockout        *knockoutState
	prevKnockout    *knockoutState
	nonIsolated     *nonIsolatedGroup
	prevNonIsolated *nonIsolatedGroup
	tracker         *shapeTracker
	prevTracker     *shapeTracker
	skipped         bool
}

// whiteRowTemplate、tileRGBAPool、tileAlphaPool与defaultEngine分别保存全白瓦片行模板、离屏合成池与默认CPU引擎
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
	defaultEngine Engine = CPUEngine{}
)

// init 填充白色瓦片行模板
func init() {
	for i := range whiteRowTemplate {
		whiteRowTemplate[i] = 0xFF
	}
}

// Name 返回内置CPU引擎稳定标识
// 返回: string 引擎标识
func (CPUEngine) Name() string {
	return "cpu"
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

// Render 实现Engine Interface，通过展平命令流、包围盒Tile Binning与多核Worker完成渲染
// 入参: ctx 取消Context, scene 不可变场景, dst 目标表面, opts 渲染选项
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
	if b.limits.MaxPixels > 0 && int64(region.Dx())*int64(region.Dy()) > b.limits.MaxPixels {
		return ErrLimit
	}
	target := dst
	if opts.ColorSpace != (ColorSpace{}) && opts.ColorSpace != dst.Space {
		cp := *dst
		cp.Space = opts.ColorSpace
		target = &cp
	}
	fullRegion := region == image.Rect(0, 0, dst.Width, dst.Height)
	applyEmptyBackground := func() {
		if opts.Background == nil {
			return
		}
		bgEnc := encodeColorForSpace(*opts.Background, target.Space)
		clearSurfaceRegionEncoded(target, region, bgEnc)
		if fullRegion {
			dst.Opaque = colorOpaqueForFormat(bgEnc, target.Format)
		} else if !colorOpaqueForFormat(bgEnc, target.Format) && target.Format != PixelGray8 && target.Format != PixelGray16 {
			dst.Opaque = false
		}
	}
	if scene == nil || scene.Empty() {
		applyEmptyBackground()
		return nil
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
	ops := make([]compiledOp, 0, len(scene.ops))
	var strokeJobs []strokeCompileJob
	patCache := make(map[patternCacheKey]compiledPattern)
	if err := compileSceneOps(b, scene, rootMat, tol, 0, 0, target, opts.HDRPeakNits, patCache, &ops, &strokeJobs); err != nil {
		return err
	}
	ops = foldSingleOpBlendLayers(ops, strokeJobs)
	if len(strokeJobs) > 0 {
		if err := runStrokeJobs(b, ops, strokeJobs, workers); err != nil {
			return err
		}
	}
	if len(ops) == 0 {
		applyEmptyBackground()
		return nil
	}
	regionBounds := Rect{
		Min: Point{X: float64(region.Min.X), Y: float64(region.Min.Y)},
		Max: Point{X: float64(region.Max.X), Y: float64(region.Max.Y)},
	}
	computeLayerBounds(ops, regionBounds)
	for i := range ops {
		if ops[i].op == opDrawImage {
			ops[i].imgPlan = compileAxisAlignedImagePlan(&ops[i], region)
		}
	}
	prevOpaque := dst.Opaque
	updateDstOpaque := func() {
		if target.Format == PixelGray8 || target.Format == PixelGray16 {
			dst.Opaque = true
			return
		}
		if !opsPreserveOpaque(ops) {
			dst.Opaque = false
			return
		}
		if fullRegion {
			bgOpaque := false
			if opts.Background != nil {
				bgOpaque = colorOpaqueForFormat(encodeColorForSpace(*opts.Background, target.Space), target.Format)
			} else {
				bgOpaque = prevOpaque
			}
			dst.Opaque = bgOpaque || opsHasFullOpaqueCover(ops, region, target, opts.HDRPeakNits)
			return
		}
		if opts.Background != nil && !colorOpaqueForFormat(encodeColorForSpace(*opts.Background, target.Space), target.Format) && !opsHasFullOpaqueCover(ops, region, target, opts.HDRPeakNits) {
			dst.Opaque = false
		}
	}
	hasGlobalFilter := false
	for i := range ops {
		if ops[i].op == opPushLayer && (!isPointFilter(ops[i].layer.Filter) || !isPointFilter(ops[i].layer.BackdropFilter)) {
			hasGlobalFilter = true
			break
		}
	}
	if hasGlobalFilter || (region.Dx() <= tileSize && region.Dy() <= tileSize) {
		if opts.Background != nil {
			clearSurfaceRegion(target, region, *opts.Background)
		}
		if err := renderTile(b, ops, []tileOpSpan{{start: 0, end: len(ops)}}, target, region, opts); err != nil {
			return err
		}
		updateDstOpaque()
		return nil
	}
	cols := (region.Dx() + tileSize - 1) / tileSize
	rows := (region.Dy() + tileSize - 1) / tileSize
	totalTiles := cols * rows
	bins, coverStart := binTileOps(ops, region, cols, rows, target, opts.HDRPeakNits)
	hasBg := opts.Background != nil
	var bgEncoded Color
	if hasBg {
		bgEncoded = encodeColorForSpace(*opts.Background, target.Space)
	}
	var tileIndices []int
	if !hasBg {
		tileIndices = make([]int, 0, totalTiles)
		for i := range bins {
			if len(bins[i]) > 0 {
				tileIndices = append(tileIndices, i)
			}
		}
		if len(tileIndices) == 0 {
			updateDstOpaque()
			return nil
		}
	}
	taskCount := totalTiles
	if !hasBg {
		taskCount = len(tileIndices)
	}
	if workers > taskCount {
		workers = taskCount
	}
	execTile := func(ti int) error {
		tx, ty := ti%cols, ti/cols
		tileRect := makeTileRect(region, tx, ty)
		if hasBg && coverStart[ti] < 0 {
			clearSurfaceRegionEncoded(target, tileRect, bgEncoded)
		}
		if len(bins[ti]) == 0 {
			return nil
		}
		return renderTile(b, ops, bins[ti], target, tileRect, opts)
	}
	if workers <= 1 {
		for k := range taskCount {
			ti := k
			if !hasBg {
				ti = tileIndices[k]
			}
			if err := execTile(ti); err != nil {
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
			for {
				idx := int(nextTask.Add(1) - 1)
				if idx >= taskCount || b.checkContext() != nil {
					return
				}
				ti := idx
				if !hasBg {
					ti = tileIndices[idx]
				}
				if err := execTile(ti); err != nil {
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

// foldSingleOpBlendLayers 将仅包裹单个图元且仅含混合模式的图层折叠为单图元直绘，消除多余离屏分配
// 入参: ops 展平后的命令列表, jobs 待展开描边任务列表
// 返回: []compiledOp 折叠后的命令列表
func foldSingleOpBlendLayers(ops []compiledOp, jobs []strokeCompileJob) []compiledOp {
	if len(ops) < 3 {
		return ops
	}
	hasFold := false
	for i := 0; i+2 < len(ops); i++ {
		if isSingleOpBlendLayer(ops, i) {
			hasFold = true
			break
		}
	}
	if !hasFold {
		return ops
	}
	oldToNew := make([]int, len(ops))
	out := make([]compiledOp, 0, len(ops))
	for i := 0; i < len(ops); i++ {
		if i+2 < len(ops) && isSingleOpBlendLayer(ops, i) {
			child := ops[i+1]
			child.blend = ops[i].layer.Blend
			oldToNew[i+1] = len(out)
			out = append(out, child)
			i += 2
			continue
		}
		oldToNew[i] = len(out)
		out = append(out, ops[i])
	}
	for i := range jobs {
		jobs[i].opIdx = oldToNew[jobs[i].opIdx]
	}
	return out
}

// isSingleOpBlendLayer 检查索引i处是否为可无损折叠为单图元直绘的纯混合图层
// 入参: ops 命令列表, i 起始索引
// 返回: bool 是否满足折叠条件
func isSingleOpBlendLayer(ops []compiledOp, i int) bool {
	if ops[i].op != opPushLayer || ops[i+2].op != opPopLayer {
		return false
	}
	childOp := ops[i+1].op
	if (childOp != opFill && childOp != opDrawImage && childOp != opDrawMask) || ops[i+1].blend != BlendNormal {
		return false
	}
	l := ops[i].layer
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

// runStrokeJobs 按并发度展开场景中全部描边任务并回填至各自独占的compiledOp槽位
// 入参: b 预算跟踪器, ops 编译命令列表, jobs 待展开描边任务列表, workers 并发工作数
// 返回: error 取消错误
func runStrokeJobs(b *budget, ops []compiledOp, jobs []strokeCompileJob, workers int) error {
	runOne := func(job strokeCompileJob) {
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
			ops[job.opIdx].path = stroked
			ops[job.opIdx].bounds = bounds
			ops[job.opIdx].pxBounds = rectToPixelBounds(bounds)
			ops[job.opIdx].matrix = Identity()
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
			ops[job.opIdx].path = stroked
			ops[job.opIdx].bounds = bounds
			ops[job.opIdx].pxBounds = rectToPixelBounds(bounds)
			ops[job.opIdx].matrix = drawMat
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
		ops[job.opIdx].path = stroked
		ops[job.opIdx].bounds = bounds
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
	case PixelGray8, PixelGray16:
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
// 入参: ops 已编译命令列表
// 返回: bool 是否保持全不透明不变性
func opsPreserveOpaque(ops []compiledOp) bool {
	for i := range ops {
		cmd := &ops[i]
		switch cmd.op {
		case opFill, opDrawImage, opDrawMask:
			if !blendPreservesOpaque(cmd.blend) {
				return false
			}
		case opPushLayer:
			if !blendPreservesOpaque(cmd.layer.Blend) || cmd.layer.Filter != nil || cmd.layer.BackdropFilter != nil || cmd.layer.Knockout {
				return false
			}
		}
	}
	return true
}

// opCoversTileOpaque 判断单条根层命令是否无裁剪、BlendNormal且全不透明地严格覆盖目标瓦片
// 入参: cmd 顶层命令, tileRect 瓦片像素矩形, target 目标表面, hdrPeakNits HDR峰值亮度
// 返回: bool 是否严格覆盖整瓦片
func opCoversTileOpaque(cmd *compiledOp, tileRect image.Rectangle, target *Surface, hdrPeakNits float64) bool {
	if cmd.blend != BlendNormal {
		return false
	}
	if cmd.op == opFill {
		if !cmd.isRect || cmd.paint.Kind != PaintSolid {
			return false
		}
		col := cmd.paint.Color
		if hdrPeakNits > 0 {
			col = ToneMapHDR(col, hdrPeakNits)
		}
		if !colorOpaqueForFormat(encodeColorForSpace(col, target.Space), target.Format) {
			return false
		}
		r := cmd.solidRect
		return r.Min.X <= float64(tileRect.Min.X) && r.Min.Y <= float64(tileRect.Min.Y) && r.Max.X >= float64(tileRect.Max.X) && r.Max.Y >= float64(tileRect.Max.Y)
	}
	if cmd.op == opDrawImage {
		if cmd.surface == nil || !cmd.surface.Opaque || cmd.opacity < 1 || cmd.filter == FilterBicubic || cmd.imgPlan == nil {
			return false
		}
		return cmd.imgPlan.coversTile(tileRect)
	}
	return false
}

// opsHasFullOpaqueCover 判断顶层命令流是否存在严格覆盖整视口的不透明遮挡命令
// 入参: ops 命令列表, region 渲染视口, target 目标表面, hdrPeakNits HDR峰值亮度
// 返回: bool 是否存在全视口不透明覆盖
func opsHasFullOpaqueCover(ops []compiledOp, region image.Rectangle, target *Surface, hdrPeakNits float64) bool {
	for i := 0; i < len(ops); i++ {
		if ops[i].op == opPushLayer {
			if ops[i].pairIdx > i {
				i = ops[i].pairIdx
			} else {
				break
			}
			continue
		}
		if opCoversTileOpaque(&ops[i], region, target, hdrPeakNits) {
			return true
		}
	}
	return false
}

// binTileOps 使用两遍平铺分配将顶层图元与顶层图层子树按像素包围盒保序分桶，并追踪瓦片级不透明遮挡剔除起点
// 入参: ops 已编译命令列表, region 渲染视口矩形, cols 瓦片列数, rows 瓦片行数, target 目标表面, hdrPeakNits HDR峰值亮度
// 返回: [][]tileOpSpan 各瓦片命中的保序命令区间列表, []int 各瓦片不透明遮挡起始命令索引（未命中为-1）
func binTileOps(ops []compiledOp, region image.Rectangle, cols, rows int, target *Surface, hdrPeakNits float64) ([][]tileOpSpan, []int) {
	type topItem struct {
		start, end         int
		tx0, ty0, tx1, ty1 int
	}
	totalTiles := cols * rows
	coverStart := make([]int, totalTiles)
	for i := range coverStart {
		coverStart[i] = -1
	}
	items := make([]topItem, 0, min(len(ops), 256))
	for i := 0; i < len(ops); i++ {
		start := i
		end := i + 1
		box := ops[i].pxBounds
		opaqueCand := false
		if ops[i].op == opPushLayer {
			if ops[i].pairIdx > i {
				end = ops[i].pairIdx + 1
				i = ops[i].pairIdx
			} else {
				end = len(ops)
				i = len(ops) - 1
			}
		} else if ops[i].op == opPopLayer {
			continue
		} else if ops[i].blend == BlendNormal {
			if ops[i].op == opFill && ops[i].isRect && ops[i].paint.Kind == PaintSolid {
				col := ops[i].paint.Color
				if hdrPeakNits > 0 {
					col = ToneMapHDR(col, hdrPeakNits)
				}
				opaqueCand = colorOpaqueForFormat(encodeColorForSpace(col, target.Space), target.Format)
			} else if ops[i].op == opDrawImage && ops[i].surface != nil && ops[i].surface.Opaque && ops[i].opacity == 1 && ops[i].filter != FilterBicubic && ops[i].imgPlan != nil {
				opaqueCand = true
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
		items = append(items, topItem{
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
						r := cmd.solidRect
						if r.Min.X <= float64(tileRect.Min.X) && r.Min.Y <= float64(tileRect.Min.Y) && r.Max.X >= float64(tileRect.Max.X) && r.Max.Y >= float64(tileRect.Max.Y) {
							coverStart[ti] = start
						}
					} else if cmd.imgPlan.coversTile(tileRect) {
						coverStart[ti] = start
					}
				}
			}
		}
	}
	counts := make([]int, totalTiles)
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
	bins := make([][]tileOpSpan, totalTiles)
	if totalEntries == 0 {
		return bins, coverStart
	}
	flat := make([]tileOpSpan, 0, totalEntries)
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
	return bins, coverStart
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

// compileSceneOps 递归展平嵌套Scene并收集待并发轮廓展开的Stroke任务，同时校验图层深度限额并预编译网格、底纹与渐变LUT资源
// 入参: b 预算跟踪器, s 源场景, parentMat 累积矩阵, tol 容差, depth 子场景嵌套深度, layerDepth 当前图层嵌套深度, target 目标表面, hdrPeakNits HDR峰值亮度, patCache 帧内底纹缓存, out 输出切片指针, jobs 待展开描边任务列表指针
// 返回: error 预算或取消错误
func compileSceneOps(b *budget, s *Scene, parentMat Matrix, tol float64, depth, layerDepth int, target *Surface, hdrPeakNits float64, patCache map[patternCacheKey]compiledPattern, out *[]compiledOp, jobs *[]strokeCompileJob) error {
	if b.limits.MaxLayers > 0 && (depth > b.limits.MaxLayers || layerDepth > b.limits.MaxLayers) {
		return ErrLimit
	}
	fastGrad := target.Format == PixelRGBA8Premul && target.Space.IsSRGB()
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
			paint := s.paints[c.paintIdx]
			patSurf, patTile, err := compilePatternSurface(b, paint, m, patCache)
			if err != nil {
				return err
			}
			bounds := p.Bounds().Transform(m).Expand(1, 1)
			paintInv, hasPaintInv := preparePaintMatrix(paint, m)
			if collapsed, ok := collapseSubpixelPattern(paint, patSurf, patTile, paintInv, hasPaintInv); ok {
				paint, patSurf = collapsed, nil
			}
			gradLUT, gradBgPx, gradHasBg, gradOpaque := compileGradientLUT(paint, fastGrad, hdrPeakNits)
			solidRect, isRect := pathRectTransformed(p, m)
			*out = append(*out, compiledOp{
				op:          opFill,
				bounds:      bounds,
				pxBounds:    rectToPixelBounds(bounds),
				path:        p,
				rule:        c.rule,
				paint:       paint,
				mesh:        compileMeshBVH(paint, m, tol),
				gradLUT:     gradLUT,
				gradBgPx:    gradBgPx,
				gradHasBg:   gradHasBg,
				gradOpaque:  gradOpaque,
				patternSurf: patSurf,
				patternTile: patTile,
				matrix:      m,
				paintInv:    paintInv,
				hasPaintInv: hasPaintInv,
				solidRect:   solidRect,
				isRect:      isRect,
			})
		case opStroke:
			c := s.strokeOps[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			style := s.strokes[c.strokeIdx]
			srcPath := s.paths[c.pathIdx]
			paint := s.paints[c.paintIdx]
			patSurf, patTile, err := compilePatternSurface(b, paint, m, patCache)
			if err != nil {
				return err
			}
			paintInv, hasPaintInv := preparePaintMatrix(paint, m)
			if collapsed, ok := collapseSubpixelPattern(paint, patSurf, patTile, paintInv, hasPaintInv); ok {
				paint, patSurf = collapsed, nil
			}
			gradLUT, gradBgPx, gradHasBg, gradOpaque := compileGradientLUT(paint, fastGrad, hdrPeakNits)
			opIdx := len(*out)
			*out = append(*out, compiledOp{
				op:          opFill,
				rule:        FillNonZero,
				paint:       paint,
				mesh:        compileMeshBVH(paint, m, tol),
				gradLUT:     gradLUT,
				gradBgPx:    gradBgPx,
				gradHasBg:   gradHasBg,
				gradOpaque:  gradOpaque,
				patternSurf: patSurf,
				patternTile: patTile,
				matrix:      m,
				paintInv:    paintInv,
				hasPaintInv: hasPaintInv,
			})
			*jobs = append(*jobs, strokeCompileJob{
				opIdx:    opIdx,
				path:     srcPath,
				style:    style,
				matrix:   m,
				tol:      tol,
				hairline: style.Hairline,
			})
		case opDrawImage:
			c := s.images[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			inv, hasInv := m.Invert()
			bounds := c.dst.Transform(m).Expand(1, 1)
			*out = append(*out, compiledOp{
				op:        opDrawImage,
				bounds:    bounds,
				pxBounds:  rectToPixelBounds(bounds),
				surface:   s.surfaces[c.surfIdx],
				dstRect:   c.dst,
				matrix:    m,
				invMatrix: inv,
				hasInv:    hasInv,
				filter:    c.filter,
				opacity:   c.opacity,
			})
		case opDrawMask:
			c := s.images[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			paint := s.paints[c.paintIdx]
			patSurf, patTile, err := compilePatternSurface(b, paint, m, patCache)
			if err != nil {
				return err
			}
			inv, hasInv := m.Invert()
			paintInv, hasPaintInv := preparePaintMatrix(paint, m)
			bounds := c.dst.Transform(m).Expand(1, 1)
			*out = append(*out, compiledOp{
				op:          opDrawMask,
				bounds:      bounds,
				pxBounds:    rectToPixelBounds(bounds),
				surface:     s.surfaces[c.surfIdx],
				dstRect:     c.dst,
				paint:       paint,
				mesh:        compileMeshBVH(paint, m, tol),
				patternSurf: patSurf,
				patternTile: patTile,
				matrix:      m,
				paintInv:    paintInv,
				hasPaintInv: hasPaintInv,
				invMatrix:   inv,
				hasInv:      hasInv,
				filter:      c.filter,
			})
		case opDrawScene:
			c := s.subCmds[idx]
			sub := s.subScenes[c.sceneIdx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			if c.opacity < 1 {
				if b.limits.MaxLayers > 0 && layerDepth+1 > b.limits.MaxLayers {
					return ErrLimit
				}
				*out = append(*out, compiledOp{op: opPushLayer, matrix: m, layer: LayerSpec{Opacity: new(c.opacity), Isolated: true}})
				if err := compileSceneOps(b, sub, m, tol, depth+1, layerDepth+1, target, hdrPeakNits, patCache, out, jobs); err != nil {
					return err
				}
				*out = append(*out, compiledOp{op: opPopLayer})
			} else {
				if err := compileSceneOps(b, sub, m, tol, depth+1, layerDepth, target, hdrPeakNits, patCache, out, jobs); err != nil {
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
			*out = append(*out, compiledOp{op: opPushLayer, matrix: m, layer: spec})
		case opPopLayer:
			if layerDepth > 0 {
				layerDepth--
			}
			*out = append(*out, compiledOp{op: opPopLayer})
		}
	}
	return nil
}

// computeLayerBounds 单遍预计算每个opPushLayer的配对opPopLayer索引、非隔离背景依赖与紧致子树设备包围盒
// 入参: ops 展平后的命令列表, regionBounds 渲染视口包围盒
func computeLayerBounds(ops []compiledOp, regionBounds Rect) {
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
			push.pairIdx = i
			b := top.bounds
			if !top.hasBounds {
				b = Rect{}
			}
			if push.layer.BackdropFilter != nil {
				b = regionBounds
			} else if !isPointFilter(push.layer.Filter) && !b.Empty() {
				b = regionBounds
			}
			if push.layer.Bounds != nil && !b.Empty() {
				b = b.Intersect(push.layer.Bounds.Transform(push.matrix).Expand(1, 1))
			}
			if !push.layer.Clip.Empty() && !b.Empty() {
				b = b.Intersect(push.layer.Clip.Bounds().Transform(push.matrix).Expand(1, 1))
			}
			push.bounds = b
			push.pxBounds = rectToPixelBounds(b)
			if !push.layer.Isolated && !push.layer.Knockout && top.hasNonNormal && push.layer.needsOffscreen() {
				push.needsBackdrop = true
			}
			if len(stack) > 0 {
				parent := &stack[len(stack)-1]
				if push.layer.Blend != BlendNormal || (!push.layer.Isolated && (top.hasNonNormal || push.layer.Knockout)) {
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
		case opFill, opDrawImage, opDrawMask:
			if len(stack) > 0 {
				top := &stack[len(stack)-1]
				if ops[i].blend != BlendNormal {
					top.hasNonNormal = true
				}
				if !ops[i].bounds.Empty() {
					if !top.hasBounds {
						top.bounds = ops[i].bounds
						top.hasBounds = true
					} else {
						top.bounds = top.bounds.Union(ops[i].bounds)
					}
				}
			}
		}
	}
	for _, rem := range stack {
		ops[rem.pushIdx].pairIdx = len(ops) - 1
		ops[rem.pushIdx].bounds = regionBounds
		ops[rem.pushIdx].pxBounds = rectToPixelBounds(regionBounds)
	}
}

// renderTile 在单个瓦片矩形内顺序执行命中的命令区间并处理嵌套图层合成
// 入参: b 预算跟踪器, ops 已展平命令列表, spans 该瓦片命中的命令区间列表, dst 目标表面, tileRect 瓦片像素矩形, opts 渲染选项
// 返回: error 渲染或取消错误
func renderTile(b *budget, ops []compiledOp, spans []tileOpSpan, dst *Surface, tileRect image.Rectangle, opts RenderOptions) error {
	if tileRect.Empty() || len(spans) == 0 {
		return nil
	}
	ras := acquireRasterizer(tileRect)
	defer releaseRasterizer(ras)
	tol := opts.Tolerance
	if tol <= 0 {
		tol = 0.25
	}
	curTarget := dst
	curOrigin := image.Point{}
	curClip := tileRect
	var curMask []byte
	var curKnockout *knockoutState
	var curNonIso *nonIsolatedGroup
	var curTracker *shapeTracker
	var stack []tileLayerState
	var cachedMask *SoftMask
	var cachedMaskMat Matrix
	var cachedMaskRect image.Rectangle
	var cachedMaskSurf *Surface
	var cachedMaskBuf *tileRGBABuf
	var cachedMaskMem int64
	defer func() {
		if cachedMaskBuf != nil {
			tileRGBAPool.Put(cachedMaskBuf)
		}
		if cachedMaskMem > 0 {
			b.releaseMemory(cachedMaskMem)
		}
		for i := len(stack) - 1; i >= 0; i-- {
			releaseLayerBuffers(b, &stack[i])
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
				if cmd.layer.BackdropFilter == nil && (curClip.Empty() || !cmd.pxBounds.Overlaps(tileRect)) {
					if cmd.pairIdx > i {
						i = cmd.pairIdx
						continue
					}
				}
				st := tileLayerState{
					spec:            cmd.layer,
					matrix:          cmd.matrix,
					clipRect:        curClip,
					prevMask:        curMask,
					prevTarget:      curTarget,
					prevOrigin:      curOrigin,
					prevKnockout:    curKnockout,
					prevNonIsolated: curNonIso,
					prevTracker:     curTracker,
				}
				if curClip.Empty() {
					st.skipped = true
					stack = append(stack, st)
					continue
				}
				if isPointFilter(cmd.layer.Filter) && cmd.layer.BackdropFilter == nil && !cmd.pxBounds.Empty() {
					curClip = curClip.Intersect(cmd.pxBounds)
				}
				if cmd.layer.Bounds != nil && !curClip.Empty() {
					lb := cmd.layer.Bounds.Transform(cmd.matrix)
					curClip = curClip.Intersect(rectToPixelBounds(lb))
				}
				needOffscreen := cmd.layer.needsOffscreen() || curKnockout != nil
				if !cmd.layer.Clip.Empty() && !curClip.Empty() {
					cb := cmd.layer.Clip.Bounds().Transform(cmd.matrix)
					curClip = curClip.Intersect(rectToPixelBounds(cb))
					if !curClip.Empty() {
						if rectBounds, isRect := pathAxisAlignedPixelRect(cmd.layer.Clip, cmd.matrix); isRect {
							curClip = curClip.Intersect(rectBounds)
						} else {
							maskBuf, maskPoolBuf, maskBytes, err := allocTileMask(b, tileRect)
							if err != nil {
								releaseLayerBuffers(b, &st)
								return err
							}
							st.ownMaskBuf = maskPoolBuf
							st.memBytes += maskBytes
							ras.reset(curClip)
							ras.addPath(cmd.layer.Clip, cmd.matrix, tol)
							if err := b.addEdges(int64(ras.cellCount())); err != nil {
								releaseLayerBuffers(b, &st)
								return err
							}
							tw := tileRect.Dx()
							ras.sweepBatch(cmd.layer.ClipRule, func(batch []aaSpan) {
								for _, sp := range batch {
									rowOff := (sp.y - tileRect.Min.Y) * tw
									if curMask != nil {
										for x := sp.x0; x < sp.x1; x++ {
											idx := rowOff + (x - tileRect.Min.X)
											maskBuf[idx] = uint8(div255(uint32(sp.cov) * uint32(curMask[idx])))
										}
									} else {
										for x := sp.x0; x < sp.x1; x++ {
											maskBuf[rowOff+(x-tileRect.Min.X)] = sp.cov
										}
									}
								}
							})
							if needOffscreen {
								st.layerMask = maskBuf
							} else {
								curMask = maskBuf
							}
						}
					}
				}
				if curClip.Empty() {
					releaseLayerBuffers(b, &st)
					curClip = st.clipRect
					curMask = st.prevMask
					if cmd.pairIdx > i {
						i = cmd.pairIdx
						continue
					}
					st.skipped = true
					stack = append(stack, st)
					continue
				}
				if needOffscreen {
					if st.layerMask == nil && curMask != nil {
						st.layerMask = curMask
					}
					offRect := curClip
					if !isPointFilter(cmd.layer.Filter) || cmd.layer.BackdropFilter != nil {
						offRect = tileRect
					}
					off, buf, offBytes, err := allocTileOffscreen(b, offRect, dst.Format, dst.Space)
					if err != nil {
						releaseLayerBuffers(b, &st)
						return err
					}
					st.memBytes += offBytes
					st.offscreen = off
					st.offRect = offRect
					st.ownOffBuf = buf
					if cmd.layer.Knockout {
						ks := &knockoutState{
							isolated: cmd.layer.Isolated,
							origin:   offRect.Min,
							width:    offRect.Dx(),
							shape:    make([]float32, offRect.Dx()*offRect.Dy()),
						}
						if !cmd.layer.Isolated {
							back, backBuf, backBytes, berr := allocTileOffscreen(b, offRect, dst.Format, dst.Space)
							if berr != nil {
								releaseLayerBuffers(b, &st)
								return berr
							}
							st.memBytes += backBytes
							st.ownBackBuf = backBuf
							copySurfaceRegion(back, st.prevTarget, offRect, st.prevOrigin)
							copySurfaceRegion(off, back, image.Rect(0, 0, off.Width, off.Height), image.Point{})
							ks.backdrop = back
						}
						st.knockout = ks
						curKnockout = ks
						curNonIso = nil
						curTracker = nil
					} else if cmd.needsBackdrop {
						back, backBuf, backBytes, berr := allocTileOffscreen(b, offRect, dst.Format, dst.Space)
						if berr != nil {
							releaseLayerBuffers(b, &st)
							return berr
						}
						st.memBytes += backBytes
						st.ownBackBuf = backBuf
						copySurfaceRegion(back, st.prevTarget, offRect, st.prevOrigin)
						copySurfaceRegion(off, back, image.Rect(0, 0, off.Width, off.Height), image.Point{})
						ng := &nonIsolatedGroup{
							origin:   offRect.Min,
							width:    offRect.Dx(),
							backdrop: back,
						}
						if cmd.layer.Blend != BlendNormal || (curNonIso != nil && len(curNonIso.alpha) > 0) {
							ng.alpha = make([]float32, offRect.Dx()*offRect.Dy())
						}
						st.nonIsolated = ng
						if curKnockout != nil || curTracker != nil {
							st.tracker = &shapeTracker{
								origin: offRect.Min,
								width:  offRect.Dx(),
								shape:  make([]float32, offRect.Dx()*offRect.Dy()),
							}
							curTracker = st.tracker
						}
						curKnockout = nil
						curNonIso = ng
					} else if curKnockout != nil || curTracker != nil {
						st.tracker = &shapeTracker{
							origin: offRect.Min,
							width:  offRect.Dx(),
							shape:  make([]float32, offRect.Dx()*offRect.Dy()),
						}
						curKnockout = nil
						curNonIso = nil
						curTracker = st.tracker
					} else {
						curNonIso = nil
					}
					curTarget = off
					curOrigin = offRect.Min
					curMask = nil
				}
				stack = append(stack, st)
			case opPopLayer:
				if len(stack) == 0 {
					continue
				}
				st := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				if st.offscreen != nil && !st.skipped {
					src := st.offscreen
					if st.spec.Filter != nil {
						filtered, err := st.spec.Filter.Apply(b.ctx, src)
						if err != nil {
							releaseLayerBuffers(b, &st)
							return err
						}
						if filtered != nil {
							src = filtered
						}
					}
					var softMask *Surface
					var maskLUT *[256]uint8
					if st.spec.Mask != nil {
						sameMask := cachedMaskSurf != nil && cachedMask != nil && cachedMaskMat == st.matrix && cachedMaskRect == st.offRect &&
							cachedMask.Scene == st.spec.Mask.Scene && cachedMask.Surface == st.spec.Mask.Surface &&
							cachedMask.Bounds == st.spec.Mask.Bounds && cachedMask.Matrix == st.spec.Mask.Matrix &&
							cachedMask.Backdrop == st.spec.Mask.Backdrop
						if sameMask {
							softMask = cachedMaskSurf
							maskLUT = compileSoftMaskLUT(st.spec.Mask)
						} else {
							if cachedMaskBuf != nil {
								tileRGBAPool.Put(cachedMaskBuf)
								cachedMaskBuf = nil
							}
							if cachedMaskMem > 0 {
								b.releaseMemory(cachedMaskMem)
								cachedMaskMem = 0
							}
							cachedMask, cachedMaskSurf = nil, nil
							var err error
							softMask, cachedMaskBuf, cachedMaskMem, err = renderSoftMask(b, st.spec.Mask, st.matrix, st.offRect)
							if err != nil {
								releaseLayerBuffers(b, &st)
								return err
							}
							maskLUT = compileSoftMaskLUT(st.spec.Mask)
							cachedMask = st.spec.Mask
							cachedMaskMat = st.matrix
							cachedMaskRect = st.offRect
							cachedMaskSurf = softMask
						}
					}
					maskOrigin := st.offRect.Min
					if st.spec.BackdropFilter != nil {
						if err := applyBackdropFilter(b, st.spec.BackdropFilter, st.prevTarget, st.prevOrigin, st.offRect, tileRect, curClip, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask); err != nil {
							releaseLayerBuffers(b, &st)
							return err
						}
					}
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
						compositeIntoKnockout(src, st.offRect, childShape, childBackdrop, st.prevKnockout, st.prevTarget, tileRect, curClip, st.spec.effectiveOpacity(), st.spec.Blend, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
					} else if st.knockout != nil && !st.spec.Isolated {
						compositeNonIsolatedKnockout(src, st.offRect, st.knockout, st.prevTarget, st.prevOrigin, tileRect, curClip, st.spec.effectiveOpacity(), st.spec.Blend, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
					} else if st.nonIsolated != nil {
						compositeNonIsolatedGroup(src, st.offRect, st.nonIsolated, st.prevTarget, st.prevOrigin, tileRect, curClip, st.spec.effectiveOpacity(), st.spec.Blend, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
					} else {
						compositeOffscreen(src, st.offRect.Min, st.prevTarget, st.prevOrigin, tileRect, curClip, st.spec.effectiveOpacity(), st.spec.Blend, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
					}
					if st.prevNonIsolated != nil && len(st.prevNonIsolated.alpha) > 0 {
						var childAlpha []float32
						if st.nonIsolated != nil {
							childAlpha = st.nonIsolated.alpha
						}
						mergeNonIsolatedAlpha(st.prevNonIsolated, src, childAlpha, st.offRect, tileRect, curClip, st.spec.effectiveOpacity(), softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
					}
					if st.prevTracker != nil {
						var childShape []float32
						if st.knockout != nil {
							childShape = st.knockout.shape
						} else if st.tracker != nil {
							childShape = st.tracker.shape
						}
						mergeChildShape(st.prevTracker, childShape, st.offRect, tileRect, curClip, softMask, maskOrigin, st.spec.Mask, maskLUT, st.layerMask)
					}
				}
				curTarget = st.prevTarget
				curOrigin = st.prevOrigin
				curClip = st.clipRect
				curMask = st.prevMask
				curKnockout = st.prevKnockout
				curNonIso = st.prevNonIsolated
				curTracker = st.prevTracker
				releaseLayerBuffers(b, &st)
			case opFill:
				drawClip := curClip.Intersect(cmd.pxBounds)
				if drawClip.Empty() {
					continue
				}
				if cmd.isRect && curKnockout == nil && curTracker == nil && !(curNonIso != nil && len(curNonIso.alpha) > 0) && cmd.paint.Kind == PaintSolid && curTarget.Format == PixelRGBA8Premul && curTarget.Space.IsSRGB() {
					if err := b.addEdges(4); err != nil {
						return err
					}
					fillAxisAlignedRectRGBA8(cmd.solidRect, cmd.paint.Color, cmd.blend, curTarget, curOrigin, tileRect, drawClip, curMask, opts.HDRPeakNits)
					continue
				}
				ras.reset(drawClip)
				ras.addPath(cmd.path, cmd.matrix, tol)
				if err := b.addEdges(int64(ras.cellCount())); err != nil {
					return err
				}
				fillRasterSpans(ras, cmd, curTarget, curOrigin, tileRect, curMask, curKnockout, curNonIso, curTracker, opts)
			case opDrawImage:
				if !cmd.hasInv || cmd.surface == nil {
					continue
				}
				drawClip := curClip.Intersect(cmd.pxBounds)
				if drawClip.Empty() {
					continue
				}
				drawTransformedImage(cmd, curTarget, curOrigin, tileRect, drawClip, curMask, curKnockout, curNonIso, curTracker)
			case opDrawMask:
				if !cmd.hasInv || cmd.surface == nil {
					continue
				}
				drawClip := curClip.Intersect(cmd.pxBounds)
				if drawClip.Empty() {
					continue
				}
				drawTransformedMask(cmd, curTarget, curOrigin, tileRect, drawClip, curMask, curKnockout, curNonIso, curTracker, opts)
			}
		}
	}
	return nil
}

// rectCoverage256 计算单条轴对齐矩形亚像素宽高覆盖乘积对应的8位抗锯齿覆盖率
// 入参: hCov 垂直亚像素覆盖[0..256], wCov 水平亚像素覆盖[0..256]
// 返回: uint8 8位抗锯齿覆盖率[0..255]
func rectCoverage256(hCov, wCov int32) uint8 {
	cov := (hCov * wCov) >> aaShift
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
// 入参: ras 解析光栅器, cmd 编译后的填充命令, target 目标表面, origin 目标表面像素原点, tileRect 瓦片矩形, clipMask 瓦片裁剪掩码, ks 可选挖空状态, ng 可选非隔离透明组, tr 可选形状跟踪器, opts 渲染选项
func fillRasterSpans(ras *analyticRasterizer, cmd *compiledOp, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte, ks *knockoutState, ng *nonIsolatedGroup, tr *shapeTracker, opts RenderOptions) {
	tw := tileRect.Dx()
	blend := cmd.blend
	trackAlpha := ng != nil && len(ng.alpha) > 0
	if ks == nil && tr == nil && !trackAlpha && cmd.paint.Kind == PaintSolid && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() {
		col := cmd.paint.Color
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
	if ks == nil && tr == nil && !trackAlpha && cmd.gradLUT != nil && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() {
		if cmd.hasPaintInv {
			fillGradientSpansRGBA8(ras, cmd.rule, cmd.paint.Kind, cmd.paint.Gradient, cmd.paintInv, cmd.gradLUT, cmd.gradBgPx, cmd.gradHasBg, cmd.gradOpaque, blend, target, origin, tileRect, clipMask)
		}
		return
	}
	paintInv, hasPaintInv := cmd.paintInv, cmd.hasPaintInv
	patternSurf, patternTile := cmd.patternSurf, cmd.patternTile
	toneMap := opts.HDRPeakNits > 0 && target.Format != PixelRGBA32FPremul
	const inv255 = float32(1.0 / 255.0)
	ras.sweepBatch(cmd.rule, func(spans []aaSpan) {
		for _, sp := range spans {
			y, x0, x1, cov := sp.y, sp.x0, sp.x1, sp.cov
			dy := y - origin.Y
			mRow := (y - tileRect.Min.Y) * tw
			for x := x0; x < x1; x++ {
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
				pt := Point{X: float64(x) + 0.5, Y: float64(y) + 0.5}
				col, srcSpace, ok := evalPaintAt(cmd.paint, cmd.mesh, pt, paintInv, hasPaintInv, patternSurf, patternTile)
				if ks != nil {
					var pm Color
					if ok && col.A > 0 {
						if toneMap {
							col = ToneMapHDR(col, opts.HDRPeakNits)
						}
						pm = col.Premul()
					}
					writeKnockoutPremulPixel(ks, target, x-origin.X, dy, pm, srcSpace, float32(c)*inv255, blend)
					continue
				}
				if tr != nil {
					tr.record(x, y, float32(c)*inv255)
				}
				if !ok || (col.A <= 0 && blend == BlendNormal) {
					continue
				}
				if trackAlpha && col.A > 0 {
					ng.recordAlpha(x, y, col.A*float32(c)*inv255)
				}
				if toneMap {
					col = ToneMapHDR(col, opts.HDRPeakNits)
				}
				writeBlendedPixelInSpace(target, x-origin.X, dy, col, srcSpace, c, blend)
			}
		}
	})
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

// compileGradientLUT 在帧编译阶段预构建1024级预乘RGBA8打包查找表供全帧瓦片共享
// 入参: paint 着色器, fastGrad 目标表面是否满足RGBA8 sRGB快路径, hdrPeakNits 可选HDR峰值亮度
// 返回: *[1024]uint32 打包查找表, uint32 打包背景像素, bool 是否含可见背景, bool 查找表是否全不透明
func compileGradientLUT(paint Paint, fastGrad bool, hdrPeakNits float64) (*[1024]uint32, uint32, bool, bool) {
	if !fastGrad || (paint.Kind != PaintLinear && paint.Kind != PaintRadial && paint.Kind != PaintSweep) || paint.Gradient == nil || (paint.Gradient.Sample != nil && paint.Gradient.ExactSample) {
		return nil, 0, false, false
	}
	g := paint.Gradient
	const lutSize = 1024
	const lutMax = lutSize - 1
	lut := new([lutSize]uint32)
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
		ras.sweepBatch(rule, func(spans []aaSpan) {
			for _, sp := range spans {
				y, x0, x1, cov := sp.y, sp.x0, sp.x1, sp.cov
				dy := y - origin.Y
				row := target.Data[dy*target.Stride:]
				mRow := (y - tileRect.Min.Y) * tw
				py := float64(y) + 0.5
				if fastPad {
					count := x1 - x0
					tStart := (t00 + (float64(x0)+0.5)*tdx + py*tdy) * float64(lutMax)
					dt := tdx * float64(lutMax)
					if normalBlend && clipMask == nil && cov == 255 {
						off := (x0 - origin.X) * 4
						tEnd := tStart + float64(count-1)*dt
						if opaque {
							if tStart <= 0 && tEnd <= 0 {
								fillSolid32Span(row[off:], lut[0], count)
								continue
							}
							if tStart >= lutMax && tEnd >= lutMax {
								fillSolid32Span(row[off:], lut[lutMax], count)
								continue
							}
							if dt == 0 {
								idx := 0
								if tStart >= float64(lutMax) {
									idx = lutMax
								} else if tStart > 0 {
									idx = int(tStart + 0.5)
								}
								fillSolid32Span(row[off:], lut[idx], count)
								continue
							}
							if math.Abs(tStart) < 1e9 && math.Abs(dt) < 1e7 {
								tf := fastRoundInt64(tStart*65536) + 32768
								dtf := fastRoundInt64(dt * 65536)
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
					y, x0, x1, cov := sp.y, sp.x0, sp.x1, sp.cov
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
		invSpan := 1.0 / span
		scaleLUT := float64(lutMax) * invSpan
		fastPad := affine && g.Spread == SpreadPad && g.ExtendStart && g.ExtendEnd
		m0, m1, m2, m3, m4, m5 := paintInv[0], paintInv[1], paintInv[2], paintInv[3], paintInv[4], paintInv[5]
		const twoPi = 2 * math.Pi
		startAng := math.Mod(g.StartAngle, twoPi)
		if startAng < 0 {
			startAng += twoPi
		}
		ras.sweepBatch(rule, func(spans []aaSpan) {
			for _, sp := range spans {
				y, x0, x1, cov := sp.y, sp.x0, sp.x1, sp.cov
				dy := y - origin.Y
				row := target.Data[dy*target.Stride:]
				mRow := (y - tileRect.Min.Y) * tw
				py := float64(y) + 0.5
				px0 := float64(x0) + 0.5
				lx := m0*px0 + m1*py + m2 - g.Start.X
				ly := m3*px0 + m4*py + m5 - g.Start.Y
				if normalBlend && fastPad && opaque && clipMask == nil && cov == 255 {
					off := (x0 - origin.X) * 4
					for range x1 - x0 {
						ang := math.Atan2(ly, lx) - startAng
						lx += m0
						ly += m3
						if ang < 0 {
							ang += twoPi
							if ang < 0 {
								ang += twoPi
							}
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
					if ang < 0 {
						ang += twoPi
						if ang < 0 {
							ang += twoPi
						}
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
	var invR1, scaleRadialLUT float64
	var r1Sq float64
	if concentric {
		invR1 = 1.0 / g.R1
		scaleRadialLUT = float64(lutMax) * invR1
		r1Sq = g.R1 * g.R1
	}
	ras.sweepBatch(rule, func(spans []aaSpan) {
		for _, sp := range spans {
			y, x0, x1, cov := sp.y, sp.x0, sp.x1, sp.cov
			dy := y - origin.Y
			row := target.Data[dy*target.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			py := float64(y) + 0.5
			px0 := float64(x0) + 0.5
			lx := m0*px0 + m1*py + m2
			ly := m3*px0 + m4*py + m5
			if normalBlend && fastConcentricPad && opaque && clipMask == nil && cov == 255 {
				rx := lx - g.Start.X
				ry := ly - g.Start.Y
				off := (x0 - origin.X) * 4
				for range x1 - x0 {
					d2 := rx*rx + ry*ry
					rx += m0
					ry += m3
					idx := lutMax
					if d2 < r1Sq {
						idx = min(int(math.Sqrt(d2)*scaleRadialLUT+0.5), lutMax)
					}
					binary.LittleEndian.PutUint32(row[off:], lut[idx])
					off += 4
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

// compileMeshBVH 针对网格着色器预构建只读BVH并按设备缩放换算曲面片局部平直度容差
// 入参: paint 着色器, mat 设备变换矩阵, tol 设备像素容差
// 返回: *meshBVH 预编译网格加速结构
func compileMeshBVH(paint Paint, mat Matrix, tol float64) *meshBVH {
	if paint.Kind != PaintMesh || paint.Mesh == nil {
		return nil
	}
	scale := mat.Mul(normalizeMatrix(paint.Mesh.Matrix)).MaxScale()
	localTol := tol / max(scale, 1e-6)
	return buildMeshBVH(paint.Mesh, localTol)
}

// evalPaintAt 在设备像素中心处计算任意着色器的非预乘浮点颜色及其源色彩空间
// 入参: paint 着色器, mesh 预编译网格加速结构, devPt 设备坐标, paintInv 逆变换矩阵, hasInv 是否可逆, patSurf 预渲染底纹表面, patTile 底纹框
// 返回: Color 非预乘颜色, ColorSpace 源色彩空间, bool 是否命中有效着色区域
func evalPaintAt(paint Paint, mesh *meshBVH, devPt Point, paintInv Matrix, hasInv bool, patSurf *Surface, patTile Rect) (Color, ColorSpace, bool) {
	switch paint.Kind {
	case PaintSolid:
		return paint.Color, SRGB(), paint.Color.A > 0
	case PaintLinear, PaintRadial, PaintSweep:
		if !hasInv {
			return Transparent, SRGB(), false
		}
		col, ok := sampleGradientAt(paint.Kind, paint.Gradient, paintInv.TransformPoint(devPt))
		return col, SRGB(), ok
	case PaintMesh:
		if !hasInv || mesh == nil {
			return Transparent, SRGB(), false
		}
		col, ok := mesh.sample(paintInv.TransformPoint(devPt))
		return col, SRGB(), ok
	case PaintImage:
		if !hasInv || paint.Image == nil || paint.Image.Surface == nil {
			return Transparent, SRGB(), false
		}
		lp := paintInv.TransformPoint(devPt)
		sx := math.Hypot(paintInv[0], paintInv[3])
		sy := math.Hypot(paintInv[1], paintInv[4])
		pm := sampleSurfacePremul(paint.Image.Surface, lp.X, lp.Y, paint.Image.Filter, paint.Image.Spread, sx, sy)
		if paint.Image.AlphaMask {
			a := pm.A * paint.Image.Opacity * paint.Image.MaskColor.A
			return Color{R: paint.Image.MaskColor.R, G: paint.Image.MaskColor.G, B: paint.Image.MaskColor.B, A: a}, SRGB(), a > 0
		}
		if pm.A <= 1e-6 {
			return Transparent, SRGB(), false
		}
		invA := 1 / pm.A
		return Color{R: pm.R * invA, G: pm.G * invA, B: pm.B * invA, A: pm.A * paint.Image.Opacity}, paint.Image.Surface.Space, true
	case PaintPattern:
		if !hasInv || patSurf == nil || paint.Pattern == nil {
			return Transparent, SRGB(), false
		}
		lp := paintInv.TransformPoint(devPt)
		xStep := paint.Pattern.XStep
		if xStep <= DefaultEpsilon {
			xStep = patTile.Width()
		}
		yStep := paint.Pattern.YStep
		if yStep <= DefaultEpsilon {
			yStep = patTile.Height()
		}
		if xStep <= DefaultEpsilon || yStep <= DefaultEpsilon {
			return Transparent, SRGB(), false
		}
		tx := math.Mod(lp.X-patTile.Min.X, xStep)
		if tx < 0 {
			tx += xStep
		}
		ty := math.Mod(lp.Y-patTile.Min.Y, yStep)
		if ty < 0 {
			ty += yStep
		}
		u := tx / patTile.Width() * float64(patSurf.Width)
		v := ty / patTile.Height() * float64(patSurf.Height)
		spread := SpreadNone
		if math.Abs(xStep-patTile.Width()) <= DefaultEpsilon && math.Abs(yStep-patTile.Height()) <= DefaultEpsilon {
			spread = SpreadRepeat
		}
		sx := math.Hypot(paintInv[0], paintInv[3]) * (float64(patSurf.Width) / patTile.Width())
		sy := math.Hypot(paintInv[1], paintInv[4]) * (float64(patSurf.Height) / patTile.Height())
		pm := sampleSurfacePremul(patSurf, u, v, paint.Pattern.Filter, spread, sx, sy)
		if pm.A <= 1e-6 {
			return Transparent, SRGB(), false
		}
		invA := 1 / pm.A
		return Color{R: pm.R * invA, G: pm.G * invA, B: pm.B * invA, A: pm.A}, patSurf.Space, true
	case PaintShader:
		if !hasInv || paint.Shader == nil || paint.Shader.Sample == nil {
			return Transparent, SRGB(), false
		}
		c := paint.Shader.Sample(paintInv.TransformPoint(devPt))
		return c, SRGB(), c.A > 0
	default:
		return Transparent, SRGB(), false
	}
}

// compilePatternSurface 在场景编译阶段按各向异性缩放预光栅化底纹瓷砖（支持重叠平铺周期合并与帧内去重缓存）
// 入参: b 预算跟踪器, paint 着色器, mat 图元设备矩阵, cache 帧内底纹缓存
// 返回: *Surface 瓷砖像素表面, Rect 逻辑瓷砖区域, error 内存限额或渲染错误
func compilePatternSurface(b *budget, paint Paint, mat Matrix, cache map[patternCacheKey]compiledPattern) (*Surface, Rect, error) {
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
	if cache != nil {
		if hit, ok := cache[key]; ok {
			return hit.surf, hit.tile, nil
		}
	}
	memBytes := int64(w) * int64(h) * 4
	if err := b.addMemory(memBytes); err != nil {
		return nil, Rect{}, err
	}
	surf, err := NewSurface(w, h, PixelRGBA8Premul, SRGB())
	if err != nil {
		b.releaseMemory(memBytes)
		return nil, Rect{}, err
	}
	sx := float64(w) / tile.Width()
	sy := float64(h) / tile.Height()
	baseMat := Scale(sx, sy).Mul(Translate(-tile.Min.X, -tile.Min.Y))
	if !overlapX && !overlapY {
		if err := Render(b.ctx, pat.Scene, surf, RenderOptions{Transform: baseMat, ColorSpace: SRGB(), Workers: 1, Limits: b.limits}); err != nil {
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
					b.releaseMemory(memBytes)
					return nil, Rect{}, err
				}
			}
		}
	}
	if cache != nil {
		cache[key] = compiledPattern{surf: surf, tile: tile}
	}
	return surf, tile, nil
}

// collapseSubpixelPattern 在周期平铺瓷砖于双轴均小于单设备像素时折叠为精确周期均值纯色，消除亚像素摩尔纹与高倍率盒式采样开销
// 入参: paint 底纹着色器, patSurf 预渲染瓷砖表面, patTile 逻辑瓷砖框, paintInv 逆变换矩阵, hasPaintInv 逆矩阵是否有效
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

// drawTransformedImage 将经过仿射或透视变换的像素表面采样并合成至当前目标表面，轴对齐时优先走可分离两遍高速路径
// 入参: cmd 图像指令, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 裁剪掩码, ks 可选挖空状态, ng 可选非隔离透明组, tr 可选形状跟踪器
func drawTransformedImage(cmd *compiledOp, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, ks *knockoutState, ng *nonIsolatedGroup, tr *shapeTracker) {
	trackAlpha := ng != nil && len(ng.alpha) > 0
	if tr == nil && !trackAlpha && drawAxisAlignedImage(cmd, target, origin, tileRect, clipRect, clipMask, ks) {
		return
	}
	src := cmd.surface
	dstW, dstH := cmd.dstRect.Width(), cmd.dstRect.Height()
	if dstW <= 0 || dstH <= 0 {
		return
	}
	sxToPix := float64(src.Width) / dstW
	syToPix := float64(src.Height) / dstH
	scaleX := math.Hypot(cmd.invMatrix[0], cmd.invMatrix[3]) * sxToPix
	scaleY := math.Hypot(cmd.invMatrix[1], cmd.invMatrix[4]) * syToPix
	tw := tileRect.Dx()
	blend := cmd.blend
	affine := cmd.invMatrix.IsAffine()
	const inv255 = float32(1.0 / 255.0)
	if affine {
		m0, m1, m2, m3, m4, m5 := cmd.invMatrix[0], cmd.invMatrix[1], cmd.invMatrix[2], cmd.invMatrix[3], cmd.invMatrix[4], cmd.invMatrix[5]
		dux := m0 * sxToPix
		dvx := m3 * syToPix
		srcWf, srcHf := float64(src.Width), float64(src.Height)
		filter := cmd.filter
		if filter == FilterAuto {
			if scaleX <= 1.5 && scaleY <= 1.5 {
				filter = FilterBilinear
			}
		}
		if src.Format == PixelRGBA8Premul && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() && src.Space.IsSRGB() && ks == nil && tr == nil && !trackAlpha && filter == FilterBilinear && src.Width > 1 && src.Height > 1 {
			wMax, hMax := src.Width-1, src.Height-1
			opacity := cmd.opacity
			sData, sStride := src.Data, src.Stride
			for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
				dy := y - origin.Y
				dRow := target.Data[dy*target.Stride:]
				mRow := (y - tileRect.Min.Y) * tw
				py := float64(y) + 0.5
				uRow := (m1*py+m2-cmd.dstRect.Min.X)*sxToPix + 0.5*dux
				vRow := (m4*py+m5-cmd.dstRect.Min.Y)*syToPix + 0.5*dvx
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
					fx, fy := cu-0.5, cv-0.5
					x0 := int(math.Floor(fx))
					y0 := int(math.Floor(fy))
					tx := float32(fx - float64(x0))
					ty := float32(fy - float64(y0))
					ix0 := min(max(x0, 0), wMax)
					ix1 := min(max(x0+1, 0), wMax)
					iy0 := min(max(y0, 0), hMax)
					iy1 := min(max(y0+1, 0), hMax)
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
					r8 := clampByte(float64(rf))
					g8 := clampByte(float64(gf))
					b8 := clampByte(float64(bf))
					a8 := clampByte(float64(af))
					if blend == BlendNormal && cov == 255 && a8 == 255 {
						binary.LittleEndian.PutUint32(dRow[(x-origin.X)*4:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
						continue
					}
					blendPixelRGBA8(dRow[(x-origin.X)*4:], r8, g8, b8, a8, cov, blend)
				}
			}
			return
		}
		for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
			dy := y - origin.Y
			mRow := (y - tileRect.Min.Y) * tw
			py := float64(y) + 0.5
			uRow := (m1*py+m2-cmd.dstRect.Min.X)*sxToPix + 0.5*dux
			vRow := (m4*py+m5-cmd.dstRect.Min.Y)*syToPix + 0.5*dvx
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
				pm := sampleSurfacePremul(src, cu, cv, cmd.filter, SpreadPad, scaleX, scaleY)
				if cmd.opacity < 1 {
					pm.R *= cmd.opacity
					pm.G *= cmd.opacity
					pm.B *= cmd.opacity
					pm.A *= cmd.opacity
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
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		dy := y - origin.Y
		mRow := (y - tileRect.Min.Y) * tw
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			cov := uint8(255)
			if clipMask != nil {
				cov = clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
			}
			lp := cmd.invMatrix.TransformPoint(Point{X: float64(x) + 0.5, Y: float64(y) + 0.5})
			if lp.X < cmd.dstRect.Min.X || lp.X > cmd.dstRect.Max.X || lp.Y < cmd.dstRect.Min.Y || lp.Y > cmd.dstRect.Max.Y {
				continue
			}
			u := (lp.X - cmd.dstRect.Min.X) * sxToPix
			v := (lp.Y - cmd.dstRect.Min.Y) * syToPix
			pm := sampleSurfacePremul(src, u, v, cmd.filter, SpreadPad, scaleX, scaleY)
			if cmd.opacity < 1 {
				pm.R *= cmd.opacity
				pm.G *= cmd.opacity
				pm.B *= cmd.opacity
				pm.A *= cmd.opacity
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

// drawTransformedMask 将Alpha掩码着色并合成至目标表面，轴对齐纯色Alpha8优先走可分离快路径
// 入参: cmd 掩码指令, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 裁剪掩码, ks 可选挖空状态, ng 可选非隔离透明组, tr 可选形状跟踪器, opts 渲染选项
func drawTransformedMask(cmd *compiledOp, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, ks *knockoutState, ng *nonIsolatedGroup, tr *shapeTracker, opts RenderOptions) {
	mask := cmd.surface
	dstW, dstH := cmd.dstRect.Width(), cmd.dstRect.Height()
	if dstW <= 0 || dstH <= 0 {
		return
	}
	solid := cmd.paint.Kind == PaintSolid
	solidCol := cmd.paint.Color
	toneMap := opts.HDRPeakNits > 0 && target.Format != PixelRGBA32FPremul
	if solid && toneMap {
		solidCol = ToneMapHDR(solidCol, opts.HDRPeakNits)
	}
	trackAlpha := ng != nil && len(ng.alpha) > 0
	if ks == nil && tr == nil && !trackAlpha && solid && drawAxisAlignedMask(cmd, target, origin, tileRect, clipRect, clipMask, solidCol) {
		return
	}
	paintInv, hasPaintInv := cmd.paintInv, cmd.hasPaintInv
	patternSurf, patternTile := cmd.patternSurf, cmd.patternTile
	sxToPix := float64(mask.Width) / dstW
	syToPix := float64(mask.Height) / dstH
	scaleX := math.Hypot(cmd.invMatrix[0], cmd.invMatrix[3]) * sxToPix
	scaleY := math.Hypot(cmd.invMatrix[1], cmd.invMatrix[4]) * syToPix
	tw := tileRect.Dx()
	blend := cmd.blend
	const inv255 = float32(1.0 / 255.0)
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		dy := y - origin.Y
		mRow := (y - tileRect.Min.Y) * tw
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			cov := uint8(255)
			if clipMask != nil {
				cov = clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
			}
			devPt := Point{X: float64(x) + 0.5, Y: float64(y) + 0.5}
			lp := cmd.invMatrix.TransformPoint(devPt)
			if lp.X < cmd.dstRect.Min.X || lp.X > cmd.dstRect.Max.X || lp.Y < cmd.dstRect.Min.Y || lp.Y > cmd.dstRect.Max.Y {
				continue
			}
			u := (lp.X - cmd.dstRect.Min.X) * sxToPix
			v := (lp.Y - cmd.dstRect.Min.Y) * syToPix
			pm := sampleSurfacePremul(mask, u, v, cmd.filter, SpreadPad, scaleX, scaleY)
			mAlpha := clampByte(float64(pm.A) * float64(cov))
			if mAlpha == 0 {
				continue
			}
			col := solidCol
			srcSpace := SRGB()
			ok := true
			if !solid {
				col, srcSpace, ok = evalPaintAt(cmd.paint, cmd.mesh, devPt, paintInv, hasPaintInv, patternSurf, patternTile)
				if ok && toneMap {
					col = ToneMapHDR(col, opts.HDRPeakNits)
				}
			}
			if ks != nil {
				var cpm Color
				if ok && col.A > 0 {
					cpm = col.Premul()
				}
				writeKnockoutPremulPixel(ks, target, x-origin.X, dy, cpm, srcSpace, float32(mAlpha)*inv255, blend)
				continue
			}
			if tr != nil {
				tr.record(x, y, float32(mAlpha)*inv255)
			}
			if !ok || (col.A <= 0 && blend == BlendNormal) {
				continue
			}
			if trackAlpha && col.A > 0 {
				ng.recordAlpha(x, y, col.A*float32(mAlpha)*inv255)
			}
			writeBlendedPixelInSpace(target, x-origin.X, dy, col, srcSpace, mAlpha, blend)
		}
	}
}

// writeBlendedPixelInSpace 将指定源色彩空间的非预乘浮点颜色与覆盖率合成至目标表面
// 入参: dst 目标表面, x X坐标, y Y坐标, c 非预乘颜色, srcSpace 源色彩空间, cov 覆盖率, mode 混合模式
func writeBlendedPixelInSpace(dst *Surface, x, y int, c Color, srcSpace ColorSpace, cov uint8, mode BlendMode) {
	if dst.Format == PixelRGBA8Premul && dst.Space.IsSRGB() && (srcSpace.IsSRGB() || srcSpace.IsLinear()) && mode == BlendNormal {
		px := c.ToRGBA8()
		o := y*dst.Stride + x*4
		blendPixelRGBA8(dst.Data[o:], px.R, px.G, px.B, px.A, cov, BlendNormal)
		return
	}
	writeBlendedPremulPixelInSpace(dst, x, y, c.Premul(), srcSpace, cov, mode)
}

// writeBlendedPremulPixelInSpace 将指定源色彩空间的预乘浮点颜色与覆盖率合成至任意目标表面
// 入参: dst 目标表面, x X坐标, y Y坐标, pm 预乘颜色, srcSpace 源色彩空间, cov 覆盖率, mode 混合模式
func writeBlendedPremulPixelInSpace(dst *Surface, x, y int, pm Color, srcSpace ColorSpace, cov uint8, mode BlendMode) {
	if cov == 0 {
		return
	}
	if cov < 255 {
		f := float32(cov) / 255.0
		pm.R *= f
		pm.G *= f
		pm.B *= f
		pm.A *= f
	}
	if dst.Format == PixelRGBA8Premul && dst.Space.IsSRGB() && (srcSpace.IsSRGB() || srcSpace.IsLinear()) {
		o := y*dst.Stride + x*4
		blendPixelRGBA8(
			dst.Data[o:],
			clampByte(float64(pm.R)*255.0),
			clampByte(float64(pm.G)*255.0),
			clampByte(float64(pm.B)*255.0),
			clampByte(float64(pm.A)*255.0),
			255,
			mode,
		)
		return
	}
	cur := dst.PixelPremulAt(x, y)
	dst.setPixelPremulRaw(x, y, blendPremulInSpace(pm, cur, srcSpace, dst.Space, mode))
}

// blendPremulInSpace 在源与目标色彩空间之间执行sRGB、线性、Gamma、广色域/HDR或自定义ColorTransform预乘混合
// 入参: src 源空间预乘色, dst 目标空间预乘底色, srcSpace 源色彩空间, dstSpace 目标色彩空间, mode 混合模式
// 返回: Color 目标空间预乘结果
func blendPremulInSpace(src, dst Color, srcSpace, dstSpace ColorSpace, mode BlendMode) Color {
	srcDecode := srcSpace
	if srcDecode.IsLinear() {
		srcDecode = SRGB()
	}
	if dstSpace.IsSRGB() {
		if srcDecode.IsSRGB() {
			return BlendPremul(src, dst, mode)
		}
		srcSRGB := premulConvertSpace(premulConvertSpace(src, srcDecode, true), SRGB(), false)
		return BlendPremul(srcSRGB, dst, mode)
	}
	if dstSpace.IsLinear() {
		out := BlendPremul(premulConvertSpace(src, srcDecode, true), premulConvertSpace(dst, SRGB(), true), mode)
		return premulConvertSpace(out, SRGB(), false)
	}
	if dstSpace.Transform == nil && dstSpace.Primaries == PrimariesSRGB && dstSpace.Transfer == TransferGamma && dstSpace.Gamma > 0 {
		if srcDecode.IsSRGB() {
			srcDecode = dstSpace
		}
		out := BlendPremul(premulConvertSpace(src, srcDecode, true), premulConvertSpace(dst, dstSpace, true), mode)
		return premulConvertSpace(out, dstSpace, false)
	}
	srcLin := premulConvertSpace(src, srcDecode, true)
	dstLin := premulConvertSpace(dst, dstSpace, true)
	return premulConvertSpace(BlendPremul(srcLin, dstLin, mode), dstSpace, false)
}

// encodeColorForSpace 将sRGB背景色编码到广色域/HDR或自定义目标色彩空间
// 入参: c sRGB非预乘颜色, dstSpace 目标色彩空间
// 返回: Color 目标空间编码颜色
func encodeColorForSpace(c Color, dstSpace ColorSpace) Color {
	if dstSpace.IsSRGB() || dstSpace.IsLinear() || (dstSpace.Transform == nil && dstSpace.Primaries == PrimariesSRGB && dstSpace.Transfer == TransferGamma) {
		return c
	}
	return dstSpace.FromLinear(SRGB().ToLinear(c))
}

// premulConvertSpace 在预乘表示与指定色彩空间的线性或编码域之间执行安全转换
// 入参: pm 预乘颜色, space 色彩空间, toLinear true表示解码到线性空间, false表示从线性空间编码
// 返回: Color 转换后的预乘颜色
func premulConvertSpace(pm Color, space ColorSpace, toLinear bool) Color {
	if pm.A <= 1e-6 {
		return Transparent
	}
	inv := 1 / pm.A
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
		fillSolid32Span(first, v, region.Dx())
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

// fillSolid32Span 以倍增拷贝方式向目标缓冲高速写入连续打包RGBA8像素
// 入参: dst 目标起始切片, px 打包像素值, count 像素数
func fillSolid32Span(dst []byte, px uint32, count int) {
	if count <= 0 {
		return
	}
	n := count * 4
	_ = dst[n-1]
	if count <= 8 {
		for i := 0; i < n; i += 4 {
			binary.LittleEndian.PutUint32(dst[i:], px)
		}
		return
	}
	binary.LittleEndian.PutUint32(dst[0:], px)
	binary.LittleEndian.PutUint32(dst[4:], px)
	binary.LittleEndian.PutUint32(dst[8:], px)
	binary.LittleEndian.PutUint32(dst[12:], px)
	for filled := 16; filled < n; filled <<= 1 {
		copy(dst[filled:n], dst[:filled])
	}
}

// allocTileMask 从复用池或按需分配与瓦片同尺寸的Alpha8裁剪掩码缓冲
// 入参: b 预算跟踪器, tileRect 瓦片矩形
// 返回: []byte 掩码缓冲, *tileAlphaBuf 若来自复用池则返回缓冲指针, int64 记账字节数, error 内存限额错误
func allocTileMask(b *budget, tileRect image.Rectangle) ([]byte, *tileAlphaBuf, int64, error) {
	size := tileRect.Dx() * tileRect.Dy()
	if size <= tileSize*tileSize {
		tb := tileAlphaPool.Get().(*tileAlphaBuf)
		buf := tb.data[:size]
		clear(buf)
		return buf, tb, 0, nil
	}
	mem := int64(size)
	if err := b.addMemory(mem); err != nil {
		return nil, nil, 0, err
	}
	return make([]byte, size), nil, mem, nil
}

// allocTileOffscreen 从复用池或按需分配瓦片级离屏合成表面
// 入参: b 预算跟踪器, tileRect 瓦片矩形, format 像素格式, space 色彩空间
// 返回: *Surface 离屏表面, *tileRGBABuf 若来自复用池则返回缓冲指针, int64 记账字节数, error 内存限额错误
func allocTileOffscreen(b *budget, tileRect image.Rectangle, format PixelFormat, space ColorSpace) (*Surface, *tileRGBABuf, int64, error) {
	w, h := tileRect.Dx(), tileRect.Dy()
	if format == PixelRGBA8Premul && w*h <= tileSize*tileSize {
		tb := tileRGBAPool.Get().(*tileRGBABuf)
		n := w * h * 4
		buf := tb.data[:n]
		clear(buf)
		tb.surf = Surface{Width: w, Height: h, Stride: w * 4, Channels: 4, Format: PixelRGBA8Premul, Space: space, Data: buf}
		return &tb.surf, tb, 0, nil
	}
	mem := int64(w) * int64(h) * int64(format.BytesPerPixel())
	if err := b.addMemory(mem); err != nil {
		return nil, nil, 0, err
	}
	s, err := NewSurface(w, h, format, space)
	if err != nil {
		b.releaseMemory(mem)
		return nil, nil, 0, err
	}
	return s, nil, mem, nil
}

// releaseLayerBuffers 将瓦片图层借用的临时掩码与离屏缓冲归还复用池并扣减内存记账
// 入参: b 预算跟踪器, st 图层状态
func releaseLayerBuffers(b *budget, st *tileLayerState) {
	if st.memBytes > 0 {
		b.releaseMemory(st.memBytes)
		st.memBytes = 0
	}
	if st.ownMaskBuf != nil {
		tileAlphaPool.Put(st.ownMaskBuf)
		st.ownMaskBuf = nil
	}
	if st.ownOffBuf != nil {
		tileRGBAPool.Put(st.ownOffBuf)
		st.ownOffBuf = nil
	}
	if st.ownBackBuf != nil {
		tileRGBAPool.Put(st.ownBackBuf)
		st.ownBackBuf = nil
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
	return image.Rect(int(x0), int(y0), int(x1), int(y1)), true
}
