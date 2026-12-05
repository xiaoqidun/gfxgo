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
	"image"
	"math"
	"runtime"
	"sync"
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

// defaultEngine 为包级默认CPU执行引擎
var defaultEngine Engine = CPUEngine{}

// tileRGBAPool 与 tileAlphaPool 复用瓦片内离屏合成RGBA8与Alpha8临时缓冲，消除透明组大内存分配
var (
	tileRGBAPool = sync.Pool{
		New: func() any {
			return make([]byte, tileSize*tileSize*4)
		},
	}
	tileAlphaPool = sync.Pool{
		New: func() any {
			return make([]byte, tileSize*tileSize)
		},
	}
)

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

// compiledOp 保存展平子场景与变换后的设备空间光栅命令，供多线程Tile Binning只读共享
type compiledOp struct {
	op        sceneOp
	pairIdx   int
	bounds    Rect
	path      Path
	rule      FillRule
	paint     Paint
	matrix    Matrix
	invMatrix Matrix
	hasInv    bool
	surface   *Surface
	dstRect   Rect
	filter    FilterMode
	opacity   float32
	layer     LayerSpec
}

// Render 实现Engine Interface，通过展平命令流、包围盒Tile Binning与多核Worker完成渲染
// 入参: ctx 取消Context, scene 不可变场景, dst 目标表面, opts 渲染选项
// 返回: error 渲染或取消错误
func (CPUEngine) Render(ctx context.Context, scene *Scene, dst *Surface, opts RenderOptions) error {
	if dst == nil || dst.Width <= 0 || dst.Height <= 0 {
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
	if int64(region.Dx())*int64(region.Dy()) > b.limits.MaxPixels {
		return ErrLimit
	}
	if opts.Background != nil {
		clearSurfaceRegion(dst, region, *opts.Background)
	}
	if scene == nil || scene.Empty() {
		return nil
	}
	rootMat := normalizeMatrix(opts.Transform)
	tol := opts.Tolerance
	if tol <= 0 {
		tol = 0.25
	}
	var ops []compiledOp
	if err := compileSceneOps(b, scene, rootMat, tol, 0, &ops); err != nil {
		return err
	}
	if len(ops) == 0 {
		return nil
	}
	regionBounds := Rect{
		Min: Point{X: float64(region.Min.X), Y: float64(region.Min.Y)},
		Max: Point{X: float64(region.Max.X), Y: float64(region.Max.Y)},
	}
	computeLayerBounds(ops, regionBounds)
	hasGlobalFilter := false
	for i := range ops {
		if ops[i].op == opPushLayer && (ops[i].layer.Filter != nil || ops[i].layer.BackdropFilter != nil) {
			hasGlobalFilter = true
			break
		}
	}
	workers := opts.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	if hasGlobalFilter || (region.Dx() <= tileSize && region.Dy() <= tileSize) || len(ops) < 8 {
		return renderTile(b, ops, dst, region, opts)
	}
	cols := (region.Dx() + tileSize - 1) / tileSize
	rows := (region.Dy() + tileSize - 1) / tileSize
	totalTiles := cols * rows
	if workers > totalTiles {
		workers = totalTiles
	}
	if workers <= 1 {
		for ty := range rows {
			for tx := range cols {
				tileRect := makeTileRect(region, tx, ty)
				if err := renderTile(b, ops, dst, tileRect, opts); err != nil {
					return err
				}
			}
		}
		return nil
	}
	tileCh := make(chan image.Rectangle, totalTiles)
	for ty := range rows {
		for tx := range cols {
			tileCh <- makeTileRect(region, tx, ty)
		}
	}
	close(tileCh)
	var firstErr error
	var errOnce sync.Once
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for tileRect := range tileCh {
				if b.checkContext() != nil {
					return
				}
				if err := renderTile(b, ops, dst, tileRect, opts); err != nil {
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
	return b.checkContext()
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

// compileSceneOps 递归展平嵌套Scene与Stroke为设备坐标扁平命令列表并预计算设备包围盒
// 入参: b 预算跟踪器, s 源场景, parentMat 累积矩阵, tol 容差, depth 嵌套深度, out 输出切片指针
// 返回: error 预算或取消错误
func compileSceneOps(b *budget, s *Scene, parentMat Matrix, tol float64, depth int, out *[]compiledOp) error {
	if depth > b.limits.MaxLayers {
		return ErrLimit
	}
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
			inv, hasInv := m.Invert()
			*out = append(*out, compiledOp{
				op:        opFill,
				bounds:    p.Bounds().Transform(m).Expand(1, 1),
				path:      p,
				rule:      c.rule,
				paint:     s.paints[c.paintIdx],
				matrix:    m,
				invMatrix: inv,
				hasInv:    hasInv,
			})
		case opStroke:
			c := s.strokeOps[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			style := s.strokes[c.strokeIdx]
			srcPath := s.paths[c.pathIdx]
			if style.Hairline {
				devPath := srcPath.Transform(m)
				devStyle := style
				devStyle.Width = max(style.Width, 1)
				devStyle.Hairline = false
				devStyle.Tolerance = tol
				stroked, err := StrokePath(devPath, devStyle)
				if err != nil {
					continue
				}
				inv, hasInv := m.Invert()
				*out = append(*out, compiledOp{
					op:        opFill,
					bounds:    stroked.Bounds().Expand(1, 1),
					path:      stroked,
					rule:      FillNonZero,
					paint:     s.paints[c.paintIdx],
					matrix:    Identity(),
					invMatrix: inv,
					hasInv:    hasInv,
				})
				continue
			}
			localTol := tol / max(m.MaxScale(), 1e-6)
			if style.Tolerance <= 0 {
				style.Tolerance = localTol
			}
			stroked, err := StrokePath(srcPath, style)
			if err != nil || stroked.Empty() {
				continue
			}
			inv, hasInv := m.Invert()
			*out = append(*out, compiledOp{
				op:        opFill,
				bounds:    stroked.Bounds().Transform(m).Expand(1, 1),
				path:      stroked,
				rule:      FillNonZero,
				paint:     s.paints[c.paintIdx],
				matrix:    m,
				invMatrix: inv,
				hasInv:    hasInv,
			})
		case opDrawImage:
			c := s.images[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			inv, hasInv := m.Invert()
			*out = append(*out, compiledOp{
				op:        opDrawImage,
				bounds:    c.dst.Transform(m).Expand(1, 1),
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
			inv, hasInv := m.Invert()
			*out = append(*out, compiledOp{
				op:        opDrawMask,
				bounds:    c.dst.Transform(m).Expand(1, 1),
				surface:   s.surfaces[c.surfIdx],
				dstRect:   c.dst,
				paint:     s.paints[c.paintIdx],
				matrix:    m,
				invMatrix: inv,
				hasInv:    hasInv,
				filter:    c.filter,
			})
		case opDrawScene:
			c := s.subCmds[idx]
			sub := s.subScenes[c.sceneIdx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			if c.opacity < 1 {
				*out = append(*out, compiledOp{op: opPushLayer, matrix: m, layer: LayerSpec{Opacity: c.opacity, HasOpacity: true, Isolated: true}})
				if err := compileSceneOps(b, sub, m, tol, depth+1, out); err != nil {
					return err
				}
				*out = append(*out, compiledOp{op: opPopLayer})
			} else {
				if err := compileSceneOps(b, sub, m, tol, depth+1, out); err != nil {
					return err
				}
			}
		case opPushLayer:
			c := s.layerCmds[idx]
			m := parentMat.Mul(s.matrices[c.matIdx])
			spec := s.layers[c.layerIdx]
			*out = append(*out, compiledOp{op: opPushLayer, matrix: m, layer: spec})
		case opPopLayer:
			*out = append(*out, compiledOp{op: opPopLayer})
		}
	}
	return nil
}

// computeLayerBounds 单遍预计算每个opPushLayer的配对opPopLayer索引与紧致子树设备包围盒
// 入参: ops 展平后的命令列表, regionBounds 渲染视口包围盒
func computeLayerBounds(ops []compiledOp, regionBounds Rect) {
	type layerFrame struct {
		pushIdx   int
		bounds    Rect
		hasBounds bool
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
			} else if push.layer.Filter != nil && !b.Empty() {
				b = regionBounds
			}
			if push.layer.Bounds != nil && !b.Empty() {
				b = b.Intersect(push.layer.Bounds.Transform(push.matrix).Expand(1, 1))
			}
			if !push.layer.Clip.Empty() && !b.Empty() {
				b = b.Intersect(push.layer.Clip.Bounds().Transform(push.matrix).Expand(1, 1))
			}
			push.bounds = b
			if len(stack) > 0 && !b.Empty() {
				parent := &stack[len(stack)-1]
				if !parent.hasBounds {
					parent.bounds = b
					parent.hasBounds = true
				} else {
					parent.bounds = parent.bounds.Union(b)
				}
			}
		case opFill, opDrawImage, opDrawMask:
			if len(stack) > 0 && !ops[i].bounds.Empty() {
				top := &stack[len(stack)-1]
				if !top.hasBounds {
					top.bounds = ops[i].bounds
					top.hasBounds = true
				} else {
					top.bounds = top.bounds.Union(ops[i].bounds)
				}
			}
		}
	}
	for _, rem := range stack {
		ops[rem.pushIdx].pairIdx = len(ops) - 1
		ops[rem.pushIdx].bounds = regionBounds
	}
}

// tileLayerState 保存瓦片渲染执行时的单层裁剪与离屏合成状态
type tileLayerState struct {
	spec       LayerSpec
	matrix     Matrix
	clipRect   image.Rectangle
	offRect    image.Rectangle
	prevMask   []byte
	ownedMask  []byte
	layerMask  []byte
	ownMask    bool
	offscreen  *Surface
	ownOffBuf  []byte
	prevTarget *Surface
	prevOrigin image.Point
	skipped    bool
}

// renderTile 在单个瓦片矩形内顺序执行全部命中该瓦片的命令并处理嵌套图层合成
// 入参: b 预算跟踪器, ops 已展平命令列表, dst 目标表面, tileRect 瓦片像素矩形, opts 渲染选项
// 返回: error 渲染或取消错误
func renderTile(b *budget, ops []compiledOp, dst *Surface, tileRect image.Rectangle, opts RenderOptions) error {
	if tileRect.Empty() {
		return nil
	}
	tileBounds := Rect{
		Min: Point{X: float64(tileRect.Min.X), Y: float64(tileRect.Min.Y)},
		Max: Point{X: float64(tileRect.Max.X), Y: float64(tileRect.Max.Y)},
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
	var stack []tileLayerState
	defer func() {
		for i := len(stack) - 1; i >= 0; i-- {
			releaseLayerBuffers(&stack[i])
		}
	}()
	for i := 0; i < len(ops); i++ {
		if i&63 == 0 {
			if err := b.checkContext(); err != nil {
				return err
			}
		}
		cmd := &ops[i]
		switch cmd.op {
		case opPushLayer:
			if cmd.layer.BackdropFilter == nil && (curClip.Empty() || !cmd.bounds.Overlaps(tileBounds)) {
				if cmd.pairIdx > i {
					i = cmd.pairIdx
					continue
				}
			}
			st := tileLayerState{
				spec:       cmd.layer,
				matrix:     cmd.matrix,
				clipRect:   curClip,
				prevMask:   curMask,
				prevTarget: curTarget,
				prevOrigin: curOrigin,
			}
			if curClip.Empty() {
				st.skipped = true
				stack = append(stack, st)
				continue
			}
			if cmd.layer.Filter == nil && cmd.layer.BackdropFilter == nil && !cmd.bounds.Empty() {
				curClip = curClip.Intersect(rectToPixelBounds(cmd.bounds))
			}
			if cmd.layer.Bounds != nil && !curClip.Empty() {
				lb := cmd.layer.Bounds.Transform(cmd.matrix)
				lr := rectToPixelBounds(lb)
				curClip = curClip.Intersect(lr)
			}
			if !cmd.layer.Clip.Empty() && !curClip.Empty() {
				cb := cmd.layer.Clip.Bounds().Transform(cmd.matrix)
				curClip = curClip.Intersect(rectToPixelBounds(cb))
				if !curClip.Empty() {
					if rectBounds, isRect := pathAxisAlignedPixelRect(cmd.layer.Clip, cmd.matrix); isRect {
						curClip = curClip.Intersect(rectBounds)
					} else {
						maskBuf, owned, err := allocTileMask(b, tileRect)
						if err != nil {
							releaseLayerBuffers(&st)
							return err
						}
						ras.reset(curClip)
						ras.addPath(cmd.layer.Clip, cmd.matrix, tol)
						if err := b.addEdges(int64(len(ras.cells))); err != nil {
							releaseLayerBuffers(&st)
							return err
						}
						tw := tileRect.Dx()
						ras.sweep(cmd.layer.ClipRule, func(y, x0, x1 int, cov uint8) {
							rowOff := (y - tileRect.Min.Y) * tw
							for x := x0; x < x1; x++ {
								idx := rowOff + (x - tileRect.Min.X)
								if curMask != nil {
									maskBuf[idx] = uint8((uint32(cov)*uint32(curMask[idx]) + 127) / 255)
								} else {
									maskBuf[idx] = cov
								}
							}
						})
						if cmd.layer.needsOffscreen() {
							st.layerMask = maskBuf
							st.ownedMask = maskBuf
							st.ownMask = owned
						} else {
							curMask = maskBuf
							st.ownedMask = maskBuf
							st.ownMask = owned
						}
					}
				}
			}
			if curClip.Empty() {
				releaseLayerBuffers(&st)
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
			if cmd.layer.needsOffscreen() {
				if st.layerMask == nil && curMask != nil {
					st.layerMask = curMask
				}
				offRect := curClip
				if cmd.layer.Filter != nil || cmd.layer.BackdropFilter != nil || cmd.layer.Mask != nil {
					offRect = tileRect
				}
				off, buf, err := allocTileOffscreen(b, offRect, dst.Format, dst.Space)
				if err != nil {
					releaseLayerBuffers(&st)
					return err
				}
				st.offscreen = off
				st.offRect = offRect
				st.ownOffBuf = buf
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
						releaseLayerBuffers(&st)
						return err
					}
					if filtered != nil {
						src = filtered
					}
				}
				var softMask *Surface
				if st.spec.Mask != nil {
					var err error
					softMask, err = renderSoftMask(b, st.spec.Mask, st.matrix, tileRect, opts)
					if err != nil {
						releaseLayerBuffers(&st)
						return err
					}
				}
				if st.spec.BackdropFilter != nil {
					if err := applyBackdropFilter(b, st.spec.BackdropFilter, st.prevTarget, st.prevOrigin, st.offRect, tileRect, curClip, softMask, st.spec.Mask, st.layerMask); err != nil {
						releaseLayerBuffers(&st)
						return err
					}
				}
				compositeOffscreen(src, st.offRect.Min, st.prevTarget, st.prevOrigin, tileRect, curClip, st.spec.effectiveOpacity(), st.spec.Blend, softMask, st.spec.Mask, st.layerMask)
			}
			curTarget = st.prevTarget
			curOrigin = st.prevOrigin
			curClip = st.clipRect
			curMask = st.prevMask
			releaseLayerBuffers(&st)
		case opFill:
			if curClip.Empty() || !cmd.bounds.Overlaps(tileBounds) {
				continue
			}
			drawClip := curClip.Intersect(rectToPixelBounds(cmd.bounds))
			if drawClip.Empty() {
				continue
			}
			ras.reset(drawClip)
			ras.addPath(cmd.path, cmd.matrix, tol)
			if err := b.addEdges(int64(len(ras.cells))); err != nil {
				return err
			}
			if err := fillRasterSpans(b, ras, cmd, curTarget, curOrigin, tileRect, curMask, opts); err != nil {
				return err
			}
		case opDrawImage:
			if curClip.Empty() || !cmd.bounds.Overlaps(tileBounds) || !cmd.hasInv || cmd.surface == nil {
				continue
			}
			drawClip := curClip.Intersect(rectToPixelBounds(cmd.bounds))
			if drawClip.Empty() {
				continue
			}
			drawTransformedImage(cmd, curTarget, curOrigin, tileRect, drawClip, curMask)
		case opDrawMask:
			if curClip.Empty() || !cmd.bounds.Overlaps(tileBounds) || !cmd.hasInv || cmd.surface == nil {
				continue
			}
			drawClip := curClip.Intersect(rectToPixelBounds(cmd.bounds))
			if drawClip.Empty() {
				continue
			}
			if err := drawTransformedMask(b, cmd, curTarget, curOrigin, tileRect, drawClip, curMask, opts); err != nil {
				return err
			}
		}
	}
	return nil
}

// fillRasterSpans 将光栅器产出的覆盖率Span按着色器类型高速合成到目标表面
// 入参: b 预算跟踪器, ras 解析光栅器, cmd 编译后的填充命令, target 目标表面, origin 目标表面像素原点, tileRect 瓦片矩形, clipMask 瓦片裁剪掩码, opts 渲染选项
// 返回: error 内存限额或渲染错误
func fillRasterSpans(b *budget, ras *analyticRasterizer, cmd *compiledOp, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte, opts RenderOptions) error {
	tw := tileRect.Dx()
	if cmd.paint.Kind == PaintSolid && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() {
		col := cmd.paint.Color
		if opts.HDRPeakNits > 0 {
			col = ToneMapHDR(col, opts.HDRPeakNits)
		}
		px := col.ToRGBA8()
		if px.A == 0 {
			return nil
		}
		ras.sweep(cmd.rule, func(y, x0, x1 int, cov uint8) {
			dy := y - origin.Y
			row := target.Data[dy*target.Stride:]
			if clipMask == nil {
				off := (x0 - origin.X) * 4
				blendSolidSpanRGBA8(row[off:], px.R, px.G, px.B, px.A, cov, x1-x0)
				return
			}
			mRow := (y - tileRect.Min.Y) * tw
			for x := x0; x < x1; x++ {
				mc := clipMask[mRow+(x-tileRect.Min.X)]
				if mc == 0 {
					continue
				}
				c := uint8((uint32(cov)*uint32(mc) + 127) / 255)
				if c == 0 {
					continue
				}
				off := (x - origin.X) * 4
				blendPixelRGBA8(row[off:], px.R, px.G, px.B, px.A, c, BlendNormal)
			}
		})
		return nil
	}
	if (cmd.paint.Kind == PaintLinear || cmd.paint.Kind == PaintRadial) && cmd.paint.Gradient != nil && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() {
		total := cmd.matrix.Mul(normalizeMatrix(cmd.paint.Gradient.Matrix))
		if paintInv, hasInv := total.Invert(); hasInv {
			fillGradientSpansRGBA8(ras, cmd.rule, cmd.paint.Kind, cmd.paint.Gradient, paintInv, target, origin, tileRect, clipMask, opts.HDRPeakNits)
		}
		return nil
	}
	paintInv, hasPaintInv, patternSurf, patternTile, err := preparePaintState(b, cmd.paint, cmd.matrix, opts)
	if err != nil {
		return err
	}
	toneMap := opts.HDRPeakNits > 0 && target.Format != PixelRGBA32FPremul
	ras.sweep(cmd.rule, func(y, x0, x1 int, cov uint8) {
		dy := y - origin.Y
		mRow := (y - tileRect.Min.Y) * tw
		for x := x0; x < x1; x++ {
			c := cov
			if clipMask != nil {
				mc := clipMask[mRow+(x-tileRect.Min.X)]
				if mc == 0 {
					continue
				}
				c = uint8((uint32(cov)*uint32(mc) + 127) / 255)
				if c == 0 {
					continue
				}
			}
			pt := Point{X: float64(x) + 0.5, Y: float64(y) + 0.5}
			col, ok := evalPaintAt(cmd.paint, pt, paintInv, hasPaintInv, patternSurf, patternTile)
			if !ok || col.A <= 0 {
				continue
			}
			if toneMap {
				col = ToneMapHDR(col, opts.HDRPeakNits)
			}
			writeBlendedPixel(target, x-origin.X, dy, col, c, BlendNormal)
		}
	})
	return nil
}

// preparePaintState 预计算着色器局部逆矩阵并按需光栅化底纹瓷砖
// 入参: b 预算跟踪器, paint 着色器, mat 图元设备矩阵, opts 渲染选项
// 返回: Matrix 逆矩阵, bool 是否可逆, *Surface 预渲染底纹, Rect 底纹区域, error 内存限额错误
func preparePaintState(b *budget, paint Paint, mat Matrix, opts RenderOptions) (Matrix, bool, *Surface, Rect, error) {
	switch paint.Kind {
	case PaintLinear, PaintRadial, PaintSweep:
		if paint.Gradient != nil {
			inv, ok := mat.Mul(normalizeMatrix(paint.Gradient.Matrix)).Invert()
			return inv, ok, nil, Rect{}, nil
		}
	case PaintMesh:
		if paint.Mesh != nil {
			inv, ok := mat.Mul(normalizeMatrix(paint.Mesh.Matrix)).Invert()
			return inv, ok, nil, Rect{}, nil
		}
	case PaintImage:
		if paint.Image != nil {
			inv, ok := mat.Mul(normalizeMatrix(paint.Image.Matrix)).Invert()
			return inv, ok, nil, Rect{}, nil
		}
	case PaintPattern:
		if paint.Pattern != nil {
			inv, ok := mat.Mul(normalizeMatrix(paint.Pattern.Matrix)).Invert()
			surf, tile, err := preparePatternSurface(b, paint.Pattern, opts)
			return inv, ok, surf, tile, err
		}
	case PaintShader:
		if paint.Shader != nil {
			inv, ok := mat.Mul(normalizeMatrix(paint.Shader.Matrix)).Invert()
			return inv, ok, nil, Rect{}, nil
		}
	}
	return Matrix{}, false, nil, Rect{}, nil
}

// fillGradientSpansRGBA8 使用栈上256级预乘RGBA8查找表高速渲染线性与双圆径向渐变Span
// 入参: ras 解析光栅器, rule 填充规则, kind 渐变类型, g 渐变规格, paintInv 设备到渐变局部逆矩阵, target 目标RGBA8表面, origin 目标原点, tileRect 瓦片矩形, clipMask 可选裁剪掩码, hdrPeakNits 可选HDR峰值亮度
func fillGradientSpansRGBA8(ras *analyticRasterizer, rule FillRule, kind PaintKind, g *GradientSpec, paintInv Matrix, target *Surface, origin image.Point, tileRect image.Rectangle, clipMask []byte, hdrPeakNits float64) {
	var lut [256][4]uint8
	for i := range 256 {
		col := evalGradientColor(g, float64(i)/255.0)
		if hdrPeakNits > 0 {
			col = ToneMapHDR(col, hdrPeakNits)
		}
		px := col.ToRGBA8()
		lut[i] = [4]uint8{px.R, px.G, px.B, px.A}
	}
	tw := tileRect.Dx()
	if kind == PaintLinear {
		d := g.End.Sub(g.Start)
		lenSq := d.LenSq()
		var tdx, tdy, t00 float64
		if lenSq > 1e-18 {
			invLen := 1.0 / lenSq
			gx, gy := d.X*invLen, d.Y*invLen
			if paintInv.IsAffine() {
				p := paintInv.AffineParams()
				tdx = p[0]*gx + p[1]*gy
				tdy = p[2]*gx + p[3]*gy
				t00 = (p[4]-g.Start.X)*gx + (p[5]-g.Start.Y)*gy
			}
		}
		affine := paintInv.IsAffine()
		ras.sweep(rule, func(y, x0, x1 int, cov uint8) {
			dy := y - origin.Y
			row := target.Data[dy*target.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			py := float64(y) + 0.5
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
					c = uint8((uint32(cov)*uint32(mc) + 127) / 255)
					if c == 0 {
						continue
					}
				}
				mapped, ok := applySpread(curT, g.Spread, g.ExtendStart, g.ExtendEnd)
				if !ok {
					continue
				}
				idx := int(mapped*255.0 + 0.5)
				if idx < 0 {
					idx = 0
				} else if idx > 255 {
					idx = 255
				}
				px := lut[idx]
				if px[3] == 0 {
					continue
				}
				off := (x - origin.X) * 4
				blendPixelRGBA8(row[off:], px[0], px[1], px[2], px[3], c, BlendNormal)
			}
		})
		return
	}
	ras.sweep(rule, func(y, x0, x1 int, cov uint8) {
		dy := y - origin.Y
		row := target.Data[dy*target.Stride:]
		mRow := (y - tileRect.Min.Y) * tw
		py := float64(y) + 0.5
		for x := x0; x < x1; x++ {
			c := cov
			if clipMask != nil {
				mc := clipMask[mRow+(x-tileRect.Min.X)]
				if mc == 0 {
					continue
				}
				c = uint8((uint32(cov)*uint32(mc) + 127) / 255)
				if c == 0 {
					continue
				}
			}
			lp := paintInv.TransformPoint(Point{X: float64(x) + 0.5, Y: py})
			val, ok := solveTwoCircleRadial(g.Start, g.R0, g.End, g.R1, lp)
			if !ok {
				continue
			}
			mapped, ok := applySpread(val, g.Spread, g.ExtendStart, g.ExtendEnd)
			if !ok {
				continue
			}
			idx := int(mapped*255.0 + 0.5)
			if idx < 0 {
				idx = 0
			} else if idx > 255 {
				idx = 255
			}
			px := lut[idx]
			if px[3] == 0 {
				continue
			}
			off := (x - origin.X) * 4
			blendPixelRGBA8(row[off:], px[0], px[1], px[2], px[3], c, BlendNormal)
		}
	})
}

// evalPaintAt 在设备像素中心处计算任意着色器的非预乘浮点颜色
// 入参: paint 着色器, devPt 设备坐标, paintInv 逆变换矩阵, hasInv 是否可逆, patSurf 预渲染底纹表面, patTile 底纹框
// 返回: Color 非预乘颜色, bool 是否命中有效着色区域
func evalPaintAt(paint Paint, devPt Point, paintInv Matrix, hasInv bool, patSurf *Surface, patTile Rect) (Color, bool) {
	switch paint.Kind {
	case PaintSolid:
		return paint.Color, paint.Color.A > 0
	case PaintLinear, PaintRadial, PaintSweep:
		if !hasInv {
			return Transparent, false
		}
		return sampleGradientAt(paint.Kind, paint.Gradient, paintInv.TransformPoint(devPt))
	case PaintMesh:
		if !hasInv {
			return Transparent, false
		}
		return sampleMeshAt(paint.Mesh, paintInv.TransformPoint(devPt))
	case PaintImage:
		if !hasInv || paint.Image == nil || paint.Image.Surface == nil {
			return Transparent, false
		}
		lp := paintInv.TransformPoint(devPt)
		sx := math.Hypot(paintInv[0], paintInv[3])
		sy := math.Hypot(paintInv[1], paintInv[4])
		pm := sampleSurfacePremul(paint.Image.Surface, lp.X, lp.Y, paint.Image.Filter, paint.Image.Spread, sx, sy)
		if paint.Image.AlphaMask {
			a := pm.A * paint.Image.Opacity * paint.Image.MaskColor.A
			return Color{R: paint.Image.MaskColor.R, G: paint.Image.MaskColor.G, B: paint.Image.MaskColor.B, A: a}, a > 0
		}
		if pm.A <= 1e-6 {
			return Transparent, false
		}
		invA := 1 / pm.A
		return Color{R: pm.R * invA, G: pm.G * invA, B: pm.B * invA, A: pm.A * paint.Image.Opacity}, true
	case PaintPattern:
		if !hasInv || patSurf == nil || paint.Pattern == nil {
			return Transparent, false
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
			return Transparent, false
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
		pm := sampleSurfacePremul(patSurf, u, v, paint.Pattern.Filter, SpreadNone, 1, 1)
		if pm.A <= 1e-6 {
			return Transparent, false
		}
		invA := 1 / pm.A
		return Color{R: pm.R * invA, G: pm.G * invA, B: pm.B * invA, A: pm.A}, true
	case PaintShader:
		if !hasInv || paint.Shader == nil || paint.Shader.Sample == nil {
			return Transparent, false
		}
		c := paint.Shader.Sample(paintInv.TransformPoint(devPt))
		return c, c.A > 0
	default:
		return Transparent, false
	}
}

// preparePatternSurface 将矢量底纹Scene预光栅为单块瓷砖Surface供平铺采样复用
// 入参: b 预算跟踪器, pat 底纹配置, opts 渲染选项
// 返回: *Surface 瓷砖像素表面, Rect 逻辑瓷砖区域, error 内存限额错误
func preparePatternSurface(b *budget, pat *PatternSpec, opts RenderOptions) (*Surface, Rect, error) {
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
	scale := max(normalizeMatrix(pat.Matrix).MaxScale(), 1)
	w := min(max(int(math.Ceil(pat.Bounds.Width()*scale)), 1), 2048)
	h := min(max(int(math.Ceil(pat.Bounds.Height()*scale)), 1), 2048)
	if err := b.addMemory(int64(w) * int64(h) * 4); err != nil {
		return nil, Rect{}, err
	}
	surf, err := NewSurface(w, h, PixelRGBA8Premul, opts.ColorSpace)
	if err != nil {
		return nil, Rect{}, err
	}
	sx := float64(w) / pat.Bounds.Width()
	sy := float64(h) / pat.Bounds.Height()
	m := Scale(sx, sy).Mul(Translate(-pat.Bounds.Min.X, -pat.Bounds.Min.Y))
	if err := Render(b.ctx, pat.Scene, surf, RenderOptions{Transform: m, ColorSpace: opts.ColorSpace, Workers: 1, Limits: b.limits}); err != nil {
		return nil, Rect{}, err
	}
	return surf, pat.Bounds, nil
}

// drawTransformedImage 将经过仿射或透视变换的像素表面采样并合成至当前目标表面
// 入参: cmd 图像指令, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 裁剪掩码
func drawTransformedImage(cmd *compiledOp, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte) {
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
			if pm.A <= 1e-6 {
				continue
			}
			if cmd.opacity < 1 {
				pm.R *= cmd.opacity
				pm.G *= cmd.opacity
				pm.B *= cmd.opacity
				pm.A *= cmd.opacity
			}
			writeBlendedPremulPixel(target, x-origin.X, dy, pm, cov, BlendNormal)
		}
	}
}

// drawTransformedMask 将Alpha掩码着色并合成至目标表面
// 入参: b 预算跟踪器, cmd 掩码指令, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 裁剪掩码, opts 渲染选项
// 返回: error 内存限额或渲染错误
func drawTransformedMask(b *budget, cmd *compiledOp, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, opts RenderOptions) error {
	mask := cmd.surface
	dstW, dstH := cmd.dstRect.Width(), cmd.dstRect.Height()
	if dstW <= 0 || dstH <= 0 {
		return nil
	}
	paintInv, hasPaintInv, patternSurf, patternTile, err := preparePaintState(b, cmd.paint, cmd.matrix, opts)
	if err != nil {
		return err
	}
	sxToPix := float64(mask.Width) / dstW
	syToPix := float64(mask.Height) / dstH
	tw := tileRect.Dx()
	solid := cmd.paint.Kind == PaintSolid
	solidCol := cmd.paint.Color
	toneMap := opts.HDRPeakNits > 0 && target.Format != PixelRGBA32FPremul
	if solid && toneMap {
		solidCol = ToneMapHDR(solidCol, opts.HDRPeakNits)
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
			devPt := Point{X: float64(x) + 0.5, Y: float64(y) + 0.5}
			lp := cmd.invMatrix.TransformPoint(devPt)
			if lp.X < cmd.dstRect.Min.X || lp.X > cmd.dstRect.Max.X || lp.Y < cmd.dstRect.Min.Y || lp.Y > cmd.dstRect.Max.Y {
				continue
			}
			u := (lp.X - cmd.dstRect.Min.X) * sxToPix
			v := (lp.Y - cmd.dstRect.Min.Y) * syToPix
			pm := sampleSurfacePremul(mask, u, v, cmd.filter, SpreadNone, 1, 1)
			mAlpha := clampByte(float64(pm.A) * float64(cov))
			if mAlpha == 0 {
				continue
			}
			col := solidCol
			if !solid {
				var ok bool
				col, ok = evalPaintAt(cmd.paint, devPt, paintInv, hasPaintInv, patternSurf, patternTile)
				if !ok || col.A <= 0 {
					continue
				}
				if toneMap {
					col = ToneMapHDR(col, opts.HDRPeakNits)
				}
			}
			writeBlendedPixel(target, x-origin.X, dy, col, mAlpha, BlendNormal)
		}
	}
	return nil
}

// renderSoftMask 将SoftMask配置的矢量Scene或位图Surface光栅化到当前瓦片区域
// 入参: b 预算跟踪器, mask 软蒙版配置, mat 图层矩阵, tileRect 瓦片矩形, opts 渲染选项
// 返回: *Surface 与瓦片同尺寸的蒙版表面, error 预算或渲染错误
func renderSoftMask(b *budget, mask *SoftMask, mat Matrix, tileRect image.Rectangle, opts RenderOptions) (*Surface, error) {
	if mask.Surface != nil && mask.Scene == nil {
		return mask.Surface, nil
	}
	if mask.Scene == nil {
		return nil, nil
	}
	if err := b.addMemory(int64(tileRect.Dx()) * int64(tileRect.Dy()) * 4); err != nil {
		return nil, err
	}
	surf, err := NewSurface(tileRect.Dx(), tileRect.Dy(), PixelRGBA8Premul, opts.ColorSpace)
	if err != nil {
		return nil, err
	}
	if mask.Backdrop.A > 0 {
		surf.Clear(mask.Backdrop)
	}
	m := Translate(-float64(tileRect.Min.X), -float64(tileRect.Min.Y)).Mul(mat.Mul(normalizeMatrix(mask.Matrix)))
	if err := Render(b.ctx, mask.Scene, surf, RenderOptions{Transform: m, ColorSpace: opts.ColorSpace, Workers: 1, Limits: b.limits}); err != nil {
		return nil, err
	}
	return surf, nil
}

// applyBackdropFilter 截取父表面背景区域执行背景滤镜并按图层裁剪与蒙版写回父表面
// 入参: b 预算跟踪器, filter 背景滤镜, dst 父表面, dstOrigin 父表面原点, offRect 背景区域, tileRect 瓦片矩形, clipRect 裁剪区域, softMask 可选软蒙版表面, maskSpec 可选软蒙版参数, clipMask 可选裁剪掩码
// 返回: error 内存限额或滤镜错误
func applyBackdropFilter(b *budget, filter Filter, dst *Surface, dstOrigin image.Point, offRect, tileRect, clipRect image.Rectangle, softMask *Surface, maskSpec *SoftMask, clipMask []byte) error {
	w, h := offRect.Dx(), offRect.Dy()
	if err := b.addMemory(int64(w) * int64(h) * int64(dst.Format.BytesPerPixel(dst.Channels))); err != nil {
		return err
	}
	backdrop, err := NewSurface(w, h, dst.Format, dst.Space)
	if err != nil {
		return err
	}
	for y := range h {
		sy := offRect.Min.Y + y - dstOrigin.Y
		for x := range w {
			backdrop.SetPixelPremul(x, y, dst.PixelPremulAt(offRect.Min.X+x-dstOrigin.X, sy))
		}
	}
	filtered, err := filter.Apply(b.ctx, backdrop)
	if err != nil || filtered == nil {
		return err
	}
	compositeOffscreen(filtered, offRect.Min, dst, dstOrigin, tileRect, clipRect, 1, BlendSrc, softMask, maskSpec, clipMask)
	return nil
}

// compositeOffscreen 将瓦片离屏图层表面按透明度、软蒙版、裁剪掩码与混合模式合入父表面
// 入参: src 离屏表面, srcOrigin 离屏表面原点, dst 父表面, dstOrigin 父表面原点, tileRect 瓦片矩形, clipRect 有效裁剪区域, opacity 图层透明度, mode 混合模式, softMask 可选软蒙版表面, maskSpec 可选软蒙版参数, clipMask 可选裁剪掩码
func compositeOffscreen(src *Surface, srcOrigin image.Point, dst *Surface, dstOrigin image.Point, tileRect, clipRect image.Rectangle, opacity float32, mode BlendMode, softMask *Surface, maskSpec *SoftMask, clipMask []byte) {
	if opacity <= 0 {
		return
	}
	tw := tileRect.Dx()
	if src.Format == PixelRGBA8Premul && dst.Format == PixelRGBA8Premul && dst.Space.IsSRGB() && softMask == nil && mode == BlendNormal {
		opByte := uint32(clampByte(float64(opacity) * 255.0))
		if opByte == 0 {
			return
		}
		for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
			sy := y - srcOrigin.Y
			dy := y - dstOrigin.Y
			sRow := src.Data[sy*src.Stride:]
			dRow := dst.Data[dy*dst.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
				so := (x - srcOrigin.X) * 4
				sa := sRow[so+3]
				if sa == 0 {
					continue
				}
				cov := uint32(255)
				if clipMask != nil {
					cov = uint32(clipMask[mRow+(x-tileRect.Min.X)])
					if cov == 0 {
						continue
					}
				}
				scale := opByte
				if cov < 255 {
					scale = (scale*cov + 127) / 255
					if scale == 0 {
						continue
					}
				}
				sr, sg, sb := sRow[so], sRow[so+1], sRow[so+2]
				do := (x - dstOrigin.X) * 4
				if scale == 255 {
					if sa == 255 {
						dRow[do], dRow[do+1], dRow[do+2], dRow[do+3] = sr, sg, sb, 255
						continue
					}
					inv := uint32(255 - sa)
					dRow[do] = uint8(min(255, uint32(sr)+(uint32(dRow[do])*inv+127)/255))
					dRow[do+1] = uint8(min(255, uint32(sg)+(uint32(dRow[do+1])*inv+127)/255))
					dRow[do+2] = uint8(min(255, uint32(sb)+(uint32(dRow[do+2])*inv+127)/255))
					dRow[do+3] = uint8(min(255, uint32(sa)+(uint32(dRow[do+3])*inv+127)/255))
					continue
				}
				psa := (uint32(sa)*scale + 127) / 255
				if psa == 0 {
					continue
				}
				psr := (uint32(sr)*scale + 127) / 255
				psg := (uint32(sg)*scale + 127) / 255
				psb := (uint32(sb)*scale + 127) / 255
				inv := 255 - psa
				dRow[do] = uint8(min(255, psr+(uint32(dRow[do])*inv+127)/255))
				dRow[do+1] = uint8(min(255, psg+(uint32(dRow[do+1])*inv+127)/255))
				dRow[do+2] = uint8(min(255, psb+(uint32(dRow[do+2])*inv+127)/255))
				dRow[do+3] = uint8(min(255, psa+(uint32(dRow[do+3])*inv+127)/255))
			}
		}
		return
	}
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		sy := y - srcOrigin.Y
		dy := y - dstOrigin.Y
		mRow := (y - tileRect.Min.Y) * tw
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			sx := x - srcOrigin.X
			cov := uint8(255)
			if clipMask != nil {
				cov = clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
			}
			pm := src.PixelPremulAt(sx, sy)
			if pm.A <= 0 && mode == BlendNormal {
				continue
			}
			factor := opacity
			if softMask != nil && maskSpec != nil {
				mp := softMask.PixelPremulAt(x-tileRect.Min.X, y-tileRect.Min.Y)
				var mv float32
				if maskSpec.Mode == MaskLuminosity {
					mv = 0.2126*mp.R + 0.7152*mp.G + 0.0722*mp.B
				} else {
					mv = mp.A
				}
				if maskSpec.Transfer != nil {
					mv = clampUnit32(maskSpec.Transfer(mv))
				}
				factor *= mv
			}
			if factor <= 0 && mode == BlendNormal {
				continue
			}
			if factor < 1 {
				pm.R *= factor
				pm.G *= factor
				pm.B *= factor
				pm.A *= factor
			}
			writeBlendedPremulPixel(dst, x-dstOrigin.X, dy, pm, cov, mode)
		}
	}
}

// writeBlendedPixel 将非预乘浮点颜色与覆盖率合成至任意格式目标表面
// 入参: dst 目标表面, x X坐标, y Y坐标, c 非预乘颜色, cov 覆盖率, mode 混合模式
func writeBlendedPixel(dst *Surface, x, y int, c Color, cov uint8, mode BlendMode) {
	if dst.Format == PixelRGBA8Premul && dst.Space.IsSRGB() && mode == BlendNormal {
		px := c.ToRGBA8()
		o := y*dst.Stride + x*4
		blendPixelRGBA8(dst.Data[o:], px.R, px.G, px.B, px.A, cov, BlendNormal)
		return
	}
	writeBlendedPremulPixel(dst, x, y, c.Premul(), cov, mode)
}

// writeBlendedPremulPixel 将预乘浮点颜色与覆盖率合成至任意格式目标表面（支持色彩空间转换）
// 入参: dst 目标表面, x X坐标, y Y坐标, pm 预乘颜色, cov 覆盖率, mode 混合模式
func writeBlendedPremulPixel(dst *Surface, x, y int, pm Color, cov uint8, mode BlendMode) {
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
	if dst.Format == PixelRGBA8Premul && dst.Space.IsSRGB() {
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
	if !dst.Space.IsSRGB() {
		srcBlend := premulSRGBToSpace(pm, dst.Space)
		dstBlend := premulSRGBToSpace(cur, dst.Space)
		out := BlendPremul(srcBlend, dstBlend, mode)
		dst.SetPixelPremul(x, y, premulSpaceToSRGB(out, dst.Space))
		return
	}
	dst.SetPixelPremul(x, y, BlendPremul(pm, cur, mode))
}

// premulSRGBToSpace 将sRGB预乘颜色转换到指定渲染色彩空间执行线性或Gamma混合
// 入参: pm sRGB预乘颜色, space 目标混合色彩空间
// 返回: Color 目标空间预乘颜色
func premulSRGBToSpace(pm Color, space ColorSpace) Color {
	if pm.A <= 1e-6 {
		return Transparent
	}
	inv := 1 / pm.A
	straight := Color{R: pm.R * inv, G: pm.G * inv, B: pm.B * inv, A: pm.A}
	var conv Color
	if space.Transfer == TransferGamma && space.Gamma > 0 {
		conv = Color{
			R: float32(decodeTransfer(space, float64(straight.R))),
			G: float32(decodeTransfer(space, float64(straight.G))),
			B: float32(decodeTransfer(space, float64(straight.B))),
			A: straight.A,
		}
	} else {
		conv = SRGB().ToLinear(straight)
	}
	return conv.Premul()
}

// premulSpaceToSRGB 将渲染色彩空间预乘结果编码回sRGB预乘输出
// 入参: pm 渲染空间预乘颜色, space 渲染色彩空间
// 返回: Color sRGB预乘颜色
func premulSpaceToSRGB(pm Color, space ColorSpace) Color {
	if pm.A <= 1e-6 {
		return Transparent
	}
	inv := 1 / pm.A
	straight := Color{R: pm.R * inv, G: pm.G * inv, B: pm.B * inv, A: pm.A}
	var out Color
	if space.Transfer == TransferGamma && space.Gamma > 0 {
		out = Color{
			R: float32(encodeTransfer(space, float64(straight.R))),
			G: float32(encodeTransfer(space, float64(straight.G))),
			B: float32(encodeTransfer(space, float64(straight.B))),
			A: straight.A,
		}
	} else {
		out = SRGB().FromLinear(straight)
	}
	return out.Premul()
}

// clearSurfaceRegion 仅清空表面指定视口矩形内的像素
// 入参: dst 目标表面, region 像素区域, c 背景色
func clearSurfaceRegion(dst *Surface, region image.Rectangle, c Color) {
	if region == image.Rect(0, 0, dst.Width, dst.Height) {
		dst.Clear(c)
		return
	}
	if dst.Format == PixelRGBA8Premul {
		px := c.ToRGBA8()
		for y := region.Min.Y; y < region.Max.Y; y++ {
			o := y*dst.Stride + region.Min.X*4
			for x := region.Min.X; x < region.Max.X; x++ {
				dst.Data[o], dst.Data[o+1], dst.Data[o+2], dst.Data[o+3] = px.R, px.G, px.B, px.A
				o += 4
			}
		}
		return
	}
	pm := c.Premul()
	for y := region.Min.Y; y < region.Max.Y; y++ {
		for x := region.Min.X; x < region.Max.X; x++ {
			dst.SetPixelPremul(x, y, pm)
		}
	}
}

// allocTileMask 从复用池或按需分配与瓦片同尺寸的Alpha8裁剪掩码缓冲
// 入参: b 预算跟踪器, tileRect 瓦片矩形
// 返回: []byte 掩码缓冲, bool 是否来自池, error 内存限额错误
func allocTileMask(b *budget, tileRect image.Rectangle) ([]byte, bool, error) {
	size := tileRect.Dx() * tileRect.Dy()
	if size <= tileSize*tileSize {
		buf := tileAlphaPool.Get().([]byte)
		clear(buf[:size])
		return buf[:size], true, nil
	}
	if err := b.addMemory(int64(size)); err != nil {
		return nil, false, err
	}
	return make([]byte, size), false, nil
}

// allocTileOffscreen 从复用池或按需分配瓦片级离屏合成表面
// 入参: b 预算跟踪器, tileRect 瓦片矩形, format 像素格式, space 色彩空间
// 返回: *Surface 离屏表面, []byte 若来自RGBA8池则返回原切片, error 内存限额错误
func allocTileOffscreen(b *budget, tileRect image.Rectangle, format PixelFormat, space ColorSpace) (*Surface, []byte, error) {
	w, h := tileRect.Dx(), tileRect.Dy()
	if format == PixelRGBA8Premul && w*h <= tileSize*tileSize {
		buf := tileRGBAPool.Get().([]byte)
		n := w * h * 4
		clear(buf[:n])
		return &Surface{Width: w, Height: h, Stride: w * 4, Channels: 4, Format: PixelRGBA8Premul, Space: space, Data: buf[:n]}, buf, nil
	}
	if err := b.addMemory(int64(w) * int64(h) * int64(format.BytesPerPixel(0))); err != nil {
		return nil, nil, err
	}
	s, err := NewSurface(w, h, format, space)
	if err != nil {
		return nil, nil, err
	}
	return s, nil, nil
}

// releaseLayerBuffers 将瓦片图层借用的临时掩码与离屏缓冲归还复用池
// 入参: st 图层状态
func releaseLayerBuffers(st *tileLayerState) {
	if st.ownMask {
		buf := st.ownedMask
		if cap(buf) == tileSize*tileSize {
			tileAlphaPool.Put(buf[:tileSize*tileSize])
		}
		st.ownedMask = nil
		st.ownMask = false
	}
	if st.ownOffBuf != nil && cap(st.ownOffBuf) == tileSize*tileSize*4 {
		tileRGBAPool.Put(st.ownOffBuf[:tileSize*tileSize*4])
		st.ownOffBuf = nil
	}
}

// rectToPixelBounds 将浮点包围盒保守向外取整为整数像素矩形
// 入参: r 浮点矩形
// 返回: image.Rectangle 整数像素矩形
func rectToPixelBounds(r Rect) image.Rectangle {
	if r.Empty() {
		return image.Rectangle{}
	}
	return image.Rect(
		int(math.Floor(r.Min.X)),
		int(math.Floor(r.Min.Y)),
		int(math.Ceil(r.Max.X)),
		int(math.Ceil(r.Max.Y)),
	)
}

// pathAxisAlignedPixelRect 检测变换后的路径是否为整数像素对齐的轴对齐矩形（命中时可无损跳过裁剪掩码）
// 入参: p 裁剪路径, m 变换矩阵
// 返回: image.Rectangle 整数像素矩形, bool 是否为整数像素对齐矩形
func pathAxisAlignedPixelRect(p Path, m Matrix) (image.Rectangle, bool) {
	rect, ok := pathAxisAlignedRect(p, m)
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

// pathAxisAlignedRect 检测变换后的路径是否为单个轴对齐矩形
// 入参: p 裁剪路径, m 变换矩阵
// 返回: Rect 轴对齐矩形, bool 是否为纯矩形
func pathAxisAlignedRect(p Path, m Matrix) (Rect, bool) {
	if p.Empty() || !m.IsAffine() || p.Len() > 6 {
		return Rect{}, false
	}
	var pts [5]Point
	n := 0
	for seg := range p.Segments() {
		switch seg.Verb {
		case VerbMove:
			if n != 0 {
				return Rect{}, false
			}
			pts[n] = m.TransformPoint(seg.P0)
			n++
		case VerbLine:
			if n >= 5 {
				return Rect{}, false
			}
			pts[n] = m.TransformPoint(seg.P0)
			n++
		case VerbClose:
		default:
			return Rect{}, false
		}
	}
	if n == 5 && pts[4].Dist(pts[0]) <= 1e-6 {
		n = 4
	}
	if n != 4 {
		return Rect{}, false
	}
	minX, maxX := pts[0].X, pts[0].X
	minY, maxY := pts[0].Y, pts[0].Y
	for i := 1; i < 4; i++ {
		minX = min(minX, pts[i].X)
		maxX = max(maxX, pts[i].X)
		minY = min(minY, pts[i].Y)
		maxY = max(maxY, pts[i].Y)
	}
	for i := range 4 {
		a, b := pts[i], pts[(i+1)%4]
		if math.Abs(a.X-b.X) > 1e-6 && math.Abs(a.Y-b.Y) > 1e-6 {
			return Rect{}, false
		}
	}
	return Rect{Min: Point{X: minX, Y: minY}, Max: Point{X: maxX, Y: maxY}}, true
}
