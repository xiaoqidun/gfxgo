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
	"encoding/binary"
	"image"
	"image/color"
	"math"
	"sync"
	"sync/atomic"
)

// 字形Alpha8位图缓存的分片数、默认容量、尺寸阈值、线性矩阵量化倍率与无指针Slab规格常量
const (
	glyphCacheShards       = 64
	defaultGlyphCacheBytes = 16 << 20
	glyphCacheMaxDim       = 256
	glyphCacheMaxPixels    = 16384
	glyphMatQuantScale     = 4096.0
	glyphMatQuantLimit     = 5e5
	glyphEntryOverhead     = 96
	glyphSlabSize          = 64 << 10
	glyphSlabMaxAlloc      = 8 << 10
	glyphQuotaFlushThresh  = 4096
)

// defaultGlyphCache保存全局共享的16MiB默认字形缓存实例，glyphScratchPool按需懒复用冷字形光栅临时缓冲
var (
	defaultGlyphCache = NewGlyphCache(defaultGlyphCacheBytes)
	glyphScratchPool  sync.Pool
)

// glyphRasterScratch 复用冷字形单遍光栅化临时Alpha与每行有效跨度，彻底消除每冷字形16KiB栈清零与栈扩容
type glyphRasterScratch struct {
	alpha    [glyphCacheMaxPixels]byte
	rowFirst [glyphCacheMaxDim]int16
	rowLast  [glyphCacheMaxDim]int16
}

// glyphSlab 管理64KB无指针Alpha8内存块的已用偏移、实时存活字节数与封存链表指针
type glyphSlab struct {
	data      []byte
	used      int
	liveBytes int
	sealed    bool
	prev      *glyphSlab
	next      *glyphSlab
}

// GlyphOutlineFunc 按字形编号按需返回字形局部轮廓路径，无可见轮廓时返回false
type GlyphOutlineFunc func(gid uint32) (Path, bool)

// GlyphItem 描述字形序列中单个定位字形的编号与基线坐标
type GlyphItem struct {
	GID uint32
	X   float64
	Y   float64
}

// GlyphRun 描述共享同一字体、字形矩阵与轮廓回调的定位字形序列
type GlyphRun struct {
	FontID     uint64
	Glyphs     []GlyphItem
	FontMatrix Matrix
	Rule       FillRule
	Flags      uint32
	Bounds     Rect
	Outline    GlyphOutlineFunc
}

// GlyphRunTarget 为可选扩展Target接口，支持原生消费GlyphRun指令，实现方必须将传入的run.Glyphs与paint内引用视为只读视图且禁止原地修改
type GlyphRunTarget interface {
	DrawGlyphRun(run GlyphRun, matrix Matrix, paint Paint) error
}

// glyphCacheKey 唯一标识(字体ID,字形ID,线性2x2变换,1/4子像素相位,样式标记与填充规则)对应的Alpha8位图
type glyphCacheKey struct {
	fontID uint64
	gid    uint32
	flags  uint32
	qm00   int32
	qm01   int32
	qm10   int32
	qm11   int32
	subXY  uint8
	rule   FillRule
}

// glyphBitmap 保存紧凑裁剪后的只读字形Alpha8覆盖率位图及相对整像素原点的偏移
type glyphBitmap struct {
	offsetX int
	offsetY int
	width   int
	height  int
	alpha   []byte
}

// glyphCacheNode 构成并发分片Clock LRU双向链表的侵入式缓存节点
type glyphCacheNode struct {
	key        glyphCacheKey
	bm         *glyphBitmap
	slab       *glyphSlab
	bytes      int64
	prev       *glyphCacheNode
	next       *glyphCacheNode
	referenced atomic.Bool
}

// glyphCacheShard 管理单个缓存行对齐并发分片的读写锁哈希索引、侵入式Clock LRU链表、无指针Alpha Slab与局部配额统计
type glyphCacheShard struct {
	mu           sync.RWMutex
	items        map[glyphCacheKey]*glyphCacheNode
	head         *glyphCacheNode
	tail         *glyphCacheNode
	curBytes     int64
	maxBytes     int64
	pendingDelta int64
	liveBytes    atomic.Int64
	curSlab      *glyphSlab
	sealedHead   *glyphSlab
	_            [16]byte
}

// GlyphCache 提供并发安全、64分片缓存行对齐有界Clock LRU的字形Alpha8位图缓存，读命中仅加读锁并支持1/4子像素定位精度
type GlyphCache struct {
	shards     [glyphCacheShards]glyphCacheShard
	totalBytes atomic.Int64
	maxBytes   int64
}

// compiledGlyph 保存已解析设备整数起点与缓存位图的单个待贴图字形
type compiledGlyph struct {
	gx int
	gy int
	bm *glyphBitmap
}

// NewGlyphCache 创建指定内存字节上限的并发安全有界字形Alpha8位图缓存
// 入参: maxBytes 缓存最大字节数（非正时采用默认16MiB）
// 返回: *GlyphCache 字形缓存实例
func NewGlyphCache(maxBytes int64) *GlyphCache {
	if maxBytes <= 0 {
		maxBytes = defaultGlyphCacheBytes
	}
	perShard := maxBytes / glyphCacheShards
	rem := maxBytes % glyphCacheShards
	if perShard < 1 {
		perShard = 1
		rem = 0
	}
	totalMax := perShard*glyphCacheShards + rem
	c := &GlyphCache{maxBytes: totalMax}
	for i := range glyphCacheShards {
		capShard := perShard
		if int64(i) < rem {
			capShard++
		}
		c.shards[i].maxBytes = capShard
	}
	return c
}

// DefaultGlyphCache 返回全局默认共享的并发安全字形缓存实例
// 返回: *GlyphCache 全局默认字形缓存
func DefaultGlyphCache() *GlyphCache {
	return defaultGlyphCache
}

// glyphShardIndex 计算缓存键对应的分片索引
// 入参: k 字形缓存键
// 返回: int 分片索引[0..15]
func glyphShardIndex(k glyphCacheKey) int {
	h := k.fontID
	h ^= uint64(k.gid) * 0x9E3779B97F4A7C15
	h ^= uint64(k.flags)<<32 | uint64(k.subXY)
	h ^= uint64(uint32(k.qm00))<<16 ^ uint64(uint32(k.qm11))
	h ^= h >> 33
	h *= 0xff51afd7ed558ccd
	h ^= h >> 33
	return int(h & (glyphCacheShards - 1))
}

// quantizeGlyphLinear2x2 量化仿射矩阵2x2线性分量为整数缓存键字段
// 入参: m 仿射变换矩阵
// 返回: int32 m00量化值, int32 m01量化值, int32 m10量化值, int32 m11量化值, bool 是否在可量化范围内
func quantizeGlyphLinear2x2(m Matrix) (int32, int32, int32, int32, bool) {
	v0, v1, v3, v4 := m[0], m[1], m[3], m[4]
	if math.IsNaN(v0) || math.IsInf(v0, 0) || math.Abs(v0) > glyphMatQuantLimit ||
		math.IsNaN(v1) || math.IsInf(v1, 0) || math.Abs(v1) > glyphMatQuantLimit ||
		math.IsNaN(v3) || math.IsInf(v3, 0) || math.Abs(v3) > glyphMatQuantLimit ||
		math.IsNaN(v4) || math.IsInf(v4, 0) || math.Abs(v4) > glyphMatQuantLimit {
		return 0, 0, 0, 0, false
	}
	return int32(fastRoundInt64(v0 * glyphMatQuantScale)),
		int32(fastRoundInt64(v1 * glyphMatQuantScale)),
		int32(fastRoundInt64(v3 * glyphMatQuantScale)),
		int32(fastRoundInt64(v4 * glyphMatQuantScale)),
		true
}

// splitGlyphSubpixel 将浮点设备坐标按1/4像素步长拆分为整像素起点与[0..3]子像素相位
// 入参: tx 设备X坐标, ty 设备Y坐标
// 返回: int 整像素X, int 整像素Y, uint8 打包子像素相位(subX|subY<<2), bool 坐标是否在安全范围内
func splitGlyphSubpixel(tx, ty float64) (int, int, uint8, bool) {
	if math.IsNaN(tx) || math.IsInf(tx, 0) || math.Abs(tx) > 1e8 ||
		math.IsNaN(ty) || math.IsInf(ty, 0) || math.Abs(ty) > 1e8 {
		return 0, 0, 0, false
	}
	qx := int64(math.Floor(tx*4.0 + 0.5))
	qy := int64(math.Floor(ty*4.0 + 0.5))
	ix := int(qx >> 2)
	iy := int(qy >> 2)
	subX := uint8(qx & 3)
	subY := uint8(qy & 3)
	return ix, iy, subX | (subY << 2), true
}

// prepareGlyphRasterSpec 计算字形子像素仿射矩阵与扩展后光栅包围盒，并判定是否为空或超大字号
// 入参: p 字形轮廓路径, linMat 线性2x2矩阵, subXY 打包1/4子像素相位
// 返回: Matrix 子像素矩阵, image.Rectangle 光栅包围盒, bool 是否有非空像素包围盒, bool 是否满足缓存尺寸上限
func prepareGlyphRasterSpec(p Path, linMat Matrix, subXY uint8) (Matrix, image.Rectangle, bool, bool) {
	subX := float64(subXY&3) * 0.25
	subY := float64((subXY>>2)&3) * 0.25
	subMat := Matrix{
		linMat[0], linMat[1], subX,
		linMat[3], linMat[4], subY,
		0, 0, 1,
	}
	pb := rectToPixelBounds(p.Bounds().Transform(subMat).Expand(1, 1))
	if pb.Empty() {
		return subMat, pb, false, true
	}
	w, h := pb.Dx(), pb.Dy()
	if w > glyphCacheMaxDim || h > glyphCacheMaxDim || w*h > glyphCacheMaxPixels {
		return subMat, pb, false, false
	}
	return subMat, pb, true, true
}

// copyCompactGlyphRows 将单遍扫描产出的scratch按每行有效跨度紧凑拷贝至已清零目标Alpha8切片
// 入参: dst 目标紧凑切片, scratch 光栅化临时缓冲, scratchW 临时缓冲行宽, minX/minY/maxY 紧密边界, tw 紧凑宽, rowFirst/rowLast 每行非零起止列
func copyCompactGlyphRows(dst, scratch []byte, scratchW, minX, minY, maxY, tw int, rowFirst, rowLast *[glyphCacheMaxDim]int16) {
	for row := minY; row <= maxY; row++ {
		rf := int(rowFirst[row])
		if rf < 0 {
			continue
		}
		rl := int(rowLast[row])
		srcOff := row*scratchW + rf
		dstOff := (row-minY)*tw + (rf - minX)
		copy(dst[dstOff:dstOff+(rl-rf)], scratch[srcOff:srcOff+(rl-rf)])
	}
}

// acquireGlyphScratch 从懒初始化池借用冷字形光栅化临时缓冲（免16KiB前置清零）
// 返回: *glyphRasterScratch 池化临时缓冲
func acquireGlyphScratch() *glyphRasterScratch {
	if v := glyphScratchPool.Get(); v != nil {
		return v.(*glyphRasterScratch)
	}
	return new(glyphRasterScratch)
}

// releaseGlyphScratch 归还冷字形光栅化临时缓冲至对象池
// 入参: sc 临时缓冲指针
func releaseGlyphScratch(sc *glyphRasterScratch) {
	if sc != nil {
		glyphScratchPool.Put(sc)
	}
}

// rasterizeGlyphBitmapWith 使用外部复用的光栅器与池化scratch单遍产出字形紧密边界与Alpha8位图
// 入参: c 可选字形缓存, shard 缓存分片索引, ras 复用光栅器, sc 池化scratch缓冲, p 字形轮廓路径, subMat 子像素变换矩阵, pb 光栅包围盒, rule 填充规则, tol 平直容差
// 返回: *glyphBitmap 紧凑裁剪后的只读字形位图
func rasterizeGlyphBitmapWith(c *GlyphCache, shard int, ras *analyticRasterizer, sc *glyphRasterScratch, p Path, subMat Matrix, pb image.Rectangle, rule FillRule, tol float64) *glyphBitmap {
	ras.reset(pb)
	ras.addPath(p, subMat, tol)
	w := pb.Dx()
	minX, minY, maxX, maxY := ras.sweepAlphaWithBounds(rule, sc.alpha[:w*pb.Dy()], &sc.rowFirst, &sc.rowLast)
	if minX > maxX || minY > maxY {
		return &glyphBitmap{}
	}
	tw := maxX - minX + 1
	th := maxY - minY + 1
	var alpha []byte
	if c != nil {
		alpha = c.allocAlpha(shard, tw*th)
	} else {
		alpha = make([]byte, tw*th)
	}
	copyCompactGlyphRows(alpha, sc.alpha[:], w, minX, minY, maxY, tw, &sc.rowFirst, &sc.rowLast)
	return &glyphBitmap{
		offsetX: pb.Min.X + minX,
		offsetY: pb.Min.Y + minY,
		width:   tw,
		height:  th,
		alpha:   alpha,
	}
}

// rasterizeGlyphBitmap 将已校验包围盒的字形轮廓通过池化scratch单遍扫描产出紧密边界与Alpha8位图
// 入参: c 可选字形缓存, shard 缓存分片索引, p 字形轮廓路径, subMat 子像素变换矩阵, pb 光栅包围盒, rule 填充规则, tol 平直容差
// 返回: *glyphBitmap 紧凑裁剪后的只读字形位图
func rasterizeGlyphBitmap(c *GlyphCache, shard int, p Path, subMat Matrix, pb image.Rectangle, rule FillRule, tol float64) *glyphBitmap {
	ras := acquireRasterizer(pb)
	sc := acquireGlyphScratch()
	bm := rasterizeGlyphBitmapWith(c, shard, ras, sc, p, subMat, pb, rule, tol)
	releaseGlyphScratch(sc)
	releaseRasterizer(ras)
	return bm
}

// rasterizeAndPutGlyphWith 使用外部复用的光栅器与池化scratch单遍光栅化冷字形并在单次分片写锁内完成查重、Slab切分与LRU入池
// 入参: c 字形缓存, ras 复用光栅器, sc 池化scratch缓冲, k 字形缓存键, p 字形轮廓路径, subMat 子像素变换矩阵, pb 光栅包围盒, rule 填充规则, tol 平直容差
// 返回: *glyphBitmap 最终生效的只读字形位图
func rasterizeAndPutGlyphWith(c *GlyphCache, ras *analyticRasterizer, sc *glyphRasterScratch, k glyphCacheKey, p Path, subMat Matrix, pb image.Rectangle, rule FillRule, tol float64) *glyphBitmap {
	ras.reset(pb)
	ras.addPath(p, subMat, tol)
	w := pb.Dx()
	minX, minY, maxX, maxY := ras.sweepAlphaWithBounds(rule, sc.alpha[:w*pb.Dy()], &sc.rowFirst, &sc.rowLast)
	if minX > maxX || minY > maxY {
		if c != nil {
			return c.put(k, &glyphBitmap{})
		}
		return &glyphBitmap{}
	}
	tw := maxX - minX + 1
	th := maxY - minY + 1
	offX := pb.Min.X + minX
	offY := pb.Min.Y + minY
	if c == nil {
		alpha := make([]byte, tw*th)
		copyCompactGlyphRows(alpha, sc.alpha[:], w, minX, minY, maxY, tw, &sc.rowFirst, &sc.rowLast)
		return &glyphBitmap{offsetX: offX, offsetY: offY, width: tw, height: th, alpha: alpha}
	}
	return c.putFromScratch(k, offX, offY, tw, th, sc.alpha[:], w, minX, minY, maxY, &sc.rowFirst, &sc.rowLast)
}

// rasterizeAndPutGlyph 以池化scratch单遍光栅化冷字形并在单次分片写锁内完成查重、Slab切分与LRU入池
// 入参: c 字形缓存, k 字形缓存键, p 字形轮廓路径, subMat 子像素变换矩阵, pb 光栅包围盒, rule 填充规则, tol 平直容差
// 返回: *glyphBitmap 最终生效的只读字形位图
func rasterizeAndPutGlyph(c *GlyphCache, k glyphCacheKey, p Path, subMat Matrix, pb image.Rectangle, rule FillRule, tol float64) *glyphBitmap {
	ras := acquireRasterizer(pb)
	sc := acquireGlyphScratch()
	bm := rasterizeAndPutGlyphWith(c, ras, sc, k, p, subMat, pb, rule, tol)
	releaseGlyphScratch(sc)
	releaseRasterizer(ras)
	return bm
}

// blitGlyphAlpha8RGBA8 将缓存的字形Alpha8位图单遍高效合成至RGBA8 sRGB目标表面
// 入参: dst 目标RGBA8表面, origin 目标原点, tileRect 瓦片矩形, clipRect 有效裁剪矩形, clipMask 可选裁剪掩码, gx 字形设备整像素X, gy 字形设备整像素Y, bm 只读字形位图, px 预乘纯色, blend 混合模式
func blitGlyphAlpha8RGBA8(dst *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, gx, gy int, bm *glyphBitmap, px color.RGBA, blend BlendMode) {
	if bm == nil || bm.width <= 0 || bm.height <= 0 {
		return
	}
	if px.A == 0 && blend == BlendNormal {
		return
	}
	x0 := gx + bm.offsetX
	y0 := gy + bm.offsetY
	draw := image.Rect(x0, y0, x0+bm.width, y0+bm.height).Intersect(clipRect)
	if draw.Empty() {
		return
	}
	bmW := bm.width
	alpha := bm.alpha
	if blend == BlendNormal && clipMask == nil {
		spanW := draw.Max.X - draw.Min.X
		spanH := draw.Max.Y - draw.Min.Y
		dstOff := (draw.Min.Y-origin.Y)*dst.Stride + (draw.Min.X-origin.X)*4
		srcOff := (draw.Min.Y-y0)*bmW + (draw.Min.X - x0)
		if px.A == 255 {
			simdBlitGlyphRectSolid(dst.Data[dstOff:], dst.Stride, alpha[srcOff:], bmW, px.R, px.G, px.B, spanW, spanH, dst.Opaque)
			return
		}
		simdBlitGlyphRectAlpha(dst.Data[dstOff:], dst.Stride, alpha[srcOff:], bmW, px.R, px.G, px.B, px.A, spanW, spanH)
		return
	}
	tw := tileRect.Dx()
	spanW := draw.Max.X - draw.Min.X
	if clipMask != nil && blend == BlendNormal {
		solid := px.A == 255
		mOffX := draw.Min.X - tileRect.Min.X
		dOffX := draw.Min.X - origin.X
		sOffX := draw.Min.X - x0
		for y := draw.Min.Y; y < draw.Max.Y; y++ {
			dRow := dst.Data[(y-origin.Y)*dst.Stride:]
			aRow := alpha[(y-y0)*bmW+sOffX : (y-y0)*bmW+sOffX+spanW]
			mRow := (y - tileRect.Min.Y) * tw
			mask := clipMask[mRow+mOffX : mRow+mOffX+spanW]
			i := 0
			for i < spanW {
				for i+8 <= spanW && binary.LittleEndian.Uint64(mask[i:]) == 0 {
					i += 8
				}
				for i < spanW && mask[i] == 0 {
					i++
				}
				if i >= spanW {
					break
				}
				mc := mask[i]
				if mc == 255 {
					runStart := i
					i++
					for i+8 <= spanW && binary.LittleEndian.Uint64(mask[i:]) == ^uint64(0) {
						i += 8
					}
					for i < spanW && mask[i] == 255 {
						i++
					}
					runLen := i - runStart
					dstOff := (dOffX + runStart) * 4
					if solid {
						simdBlitGlyphRectSolid(dRow[dstOff:], dst.Stride, aRow[runStart:], bmW, px.R, px.G, px.B, runLen, 1, dst.Opaque)
					} else {
						simdBlitGlyphRectAlpha(dRow[dstOff:], dst.Stride, aRow[runStart:], bmW, px.R, px.G, px.B, px.A, runLen, 1)
					}
					continue
				}
				a := aRow[i]
				if a != 0 {
					if a = uint8(div255(uint32(a) * uint32(mc))); a != 0 {
						blendPixelRGBA8(dRow[(dOffX+i)*4:], px.R, px.G, px.B, px.A, a, BlendNormal)
					}
				}
				i++
			}
		}
		return
	}
	if clipMask != nil {
		mOffX := draw.Min.X - tileRect.Min.X
		dOffX := draw.Min.X - origin.X
		sOffX := draw.Min.X - x0
		for y := draw.Min.Y; y < draw.Max.Y; y++ {
			dRow := dst.Data[(y-origin.Y)*dst.Stride:]
			aRow := alpha[(y-y0)*bmW+sOffX : (y-y0)*bmW+sOffX+spanW]
			mRow := (y - tileRect.Min.Y) * tw
			mask := clipMask[mRow+mOffX : mRow+mOffX+spanW]
			i := 0
			for i < spanW {
				for i+8 <= spanW && binary.LittleEndian.Uint64(mask[i:]) == 0 {
					i += 8
				}
				for i < spanW && mask[i] == 0 {
					i++
				}
				if i >= spanW {
					break
				}
				a := aRow[i]
				if a != 0 {
					mc := mask[i]
					if mc < 255 {
						a = uint8(div255(uint32(a) * uint32(mc)))
					}
					if a != 0 {
						blendPixelRGBA8(dRow[(dOffX+i)*4:], px.R, px.G, px.B, px.A, a, blend)
					}
				}
				i++
			}
		}
		return
	}
	for y := draw.Min.Y; y < draw.Max.Y; y++ {
		dRow := dst.Data[(y-origin.Y)*dst.Stride:]
		aRow := alpha[(y-y0)*bmW:]
		for x := draw.Min.X; x < draw.Max.X; x++ {
			a := aRow[x-x0]
			if a == 0 {
				continue
			}
			blendPixelRGBA8(dRow[(x-origin.X)*4:], px.R, px.G, px.B, px.A, a, blend)
		}
	}
}

// blitGlyphAlpha8FloatClipRGBA8 在轴对齐浮点矩形裁剪下解析调制字形边缘覆盖率，保持内部满覆盖区间零掩码直通SIMD且逐bit等价于掩码光栅化
// 入参: dst 目标RGBA8表面, origin 目标原点, clipRect 整数裁剪矩形, floatClip 轴对齐浮点裁剪矩形, gx 字形设备整像素X, gy 字形设备整像素Y, bm 只读字形位图, px 预乘纯色, blend 混合模式
func blitGlyphAlpha8FloatClipRGBA8(dst *Surface, origin image.Point, clipRect image.Rectangle, floatClip Rect, gx, gy int, bm *glyphBitmap, px color.RGBA, blend BlendMode) {
	if bm == nil || bm.width <= 0 || bm.height <= 0 {
		return
	}
	if px.A == 0 && blend == BlendNormal {
		return
	}
	x0 := gx + bm.offsetX
	y0 := gy + bm.offsetY
	draw := image.Rect(x0, y0, x0+bm.width, y0+bm.height).Intersect(clipRect)
	if draw.Empty() {
		return
	}
	minXf, maxXf := float64(draw.Min.X), float64(draw.Max.X)
	minYf, maxYf := float64(draw.Min.Y), float64(draw.Max.Y)
	cy0 := max(floatClip.Min.Y, minYf)
	cy1 := min(floatClip.Max.Y, maxYf)
	if cy1 <= cy0 {
		return
	}
	fy0 := fastRoundInt64((cy0 - minYf) * aaScale)
	fy1 := fastRoundInt64((cy1 - minYf) * aaScale)
	if fy0 >= fy1 {
		return
	}
	ey0 := max(int(fy0>>aaShift), 0)
	ey1 := min(int((fy1-1)>>aaShift), draw.Dy()-1)
	if ey0 > ey1 {
		return
	}
	w := draw.Dx()
	maxFX := int64(w) << aaShift
	var fx0, fx1 int64
	if floatClip.Min.X <= minXf {
		fx0 = 0
	} else if floatClip.Min.X >= maxXf {
		return
	} else {
		fx0 = fastRoundInt64((floatClip.Min.X - minXf) * aaScale)
	}
	if floatClip.Max.X >= maxXf {
		fx1 = maxFX
	} else if floatClip.Max.X <= minXf {
		return
	} else {
		fx1 = fastRoundInt64((floatClip.Max.X - minXf) * aaScale)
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
	bmW := bm.width
	alpha := bm.alpha
	if ex0 == ex1 {
		wCov := rx1 - rx0
		pxX := draw.Min.X + ex0
		dstX := (pxX - origin.X) * 4
		srcX := pxX - x0
		for row := ey0; row <= ey1; row++ {
			yStart := max(fy0, int64(row)<<aaShift)
			yEnd := min(fy1, int64(row+1)<<aaShift)
			mc := rectCoverage256(int32(yEnd-yStart), wCov)
			if mc == 0 {
				continue
			}
			y := draw.Min.Y + row
			a := alpha[(y-y0)*bmW+srcX]
			if a == 0 {
				continue
			}
			if mc < 255 {
				a = uint8(div255(uint32(a) * uint32(mc)))
				if a == 0 {
					continue
				}
			}
			blendPixelRGBA8(dst.Data[(y-origin.Y)*dst.Stride+dstX:], px.R, px.G, px.B, px.A, a, blend)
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
	leftX := draw.Min.X + ex0
	rightX := draw.Min.X + ex1
	midX0 := draw.Min.X + midStart
	midX1 := draw.Min.X + midEnd
	fastMidSolid := blend == BlendNormal && px.A == 255
	fastMidAlpha := blend == BlendNormal && px.A < 255
	for row := ey0; row <= ey1; row++ {
		yStart := max(fy0, int64(row)<<aaShift)
		yEnd := min(fy1, int64(row+1)<<aaShift)
		hCov := int32(yEnd - yStart)
		y := draw.Min.Y + row
		dRow := dst.Data[(y-origin.Y)*dst.Stride:]
		aRow := alpha[(y-y0)*bmW:]
		if rx0 > 0 {
			if mc := rectCoverage256(hCov, aaScale-rx0); mc > 0 {
				if a := aRow[leftX-x0]; a > 0 {
					if mc < 255 {
						a = uint8(div255(uint32(a) * uint32(mc)))
					}
					if a > 0 {
						blendPixelRGBA8(dRow[(leftX-origin.X)*4:], px.R, px.G, px.B, px.A, a, blend)
					}
				}
			}
		}
		if midStart < midEnd {
			mc := rectCoverage256(hCov, aaScale)
			if mc == 255 && fastMidSolid {
				simdBlitGlyphRectSolid(dRow[(midX0-origin.X)*4:], dst.Stride, aRow[midX0-x0:], bmW, px.R, px.G, px.B, midX1-midX0, 1, dst.Opaque)
			} else if mc == 255 && fastMidAlpha {
				simdBlitGlyphRectAlpha(dRow[(midX0-origin.X)*4:], dst.Stride, aRow[midX0-x0:], bmW, px.R, px.G, px.B, px.A, midX1-midX0, 1)
			} else if mc > 0 {
				for x := midX0; x < midX1; x++ {
					a := aRow[x-x0]
					if a == 0 {
						continue
					}
					if mc < 255 {
						a = uint8(div255(uint32(a) * uint32(mc)))
						if a == 0 {
							continue
						}
					}
					blendPixelRGBA8(dRow[(x-origin.X)*4:], px.R, px.G, px.B, px.A, a, blend)
				}
			}
		}
		if rx1 < aaScale {
			if mc := rectCoverage256(hCov, rx1); mc > 0 {
				if a := aRow[rightX-x0]; a > 0 {
					if mc < 255 {
						a = uint8(div255(uint32(a) * uint32(mc)))
					}
					if a > 0 {
						blendPixelRGBA8(dRow[(rightX-origin.X)*4:], px.R, px.G, px.B, px.A, a, blend)
					}
				}
			}
		}
	}
}

// Clear 清空字形缓存中的全部条目并归零占用统计
func (c *GlyphCache) Clear() {
	if c == nil {
		return
	}
	for i := range glyphCacheShards {
		s := &c.shards[i]
		s.mu.Lock()
		flushed := s.curBytes - s.pendingDelta
		if flushed != 0 {
			c.totalBytes.Add(-flushed)
		}
		s.curBytes = 0
		s.pendingDelta = 0
		s.liveBytes.Store(0)
		s.items = nil
		s.head = nil
		s.tail = nil
		s.curSlab = nil
		s.sealedHead = nil
		s.mu.Unlock()
	}
}

// pushSealedSlabLocked 将已封存且尚有存活字节的Slab挂入分片封存链表头部
// 入参: sl 待封存Slab指针
func (s *glyphCacheShard) pushSealedSlabLocked(sl *glyphSlab) {
	sl.sealed = true
	sl.prev = nil
	sl.next = s.sealedHead
	if s.sealedHead != nil {
		s.sealedHead.prev = sl
	}
	s.sealedHead = sl
}

// unlinkSealedSlabLocked 从分片封存链表中摘除指定Slab
// 入参: sl 待摘除Slab指针
func (s *glyphCacheShard) unlinkSealedSlabLocked(sl *glyphSlab) {
	if sl.prev != nil {
		sl.prev.next = sl.next
	} else if s.sealedHead == sl {
		s.sealedHead = sl.next
	}
	if sl.next != nil {
		sl.next.prev = sl.prev
	}
	sl.prev = nil
	sl.next = nil
	sl.sealed = false
}

// allocAlphaLocked 在调用方已持有分片写锁时从分片无指针Slab切分已清零Alpha8切片并可选计入Slab存活字节
// 入参: n 所需字节数, trackLive 是否计入Slab存活字节数
// 返回: []byte 长度为n且容量锁定为n的清零字节切片, *glyphSlab 所属Slab指针
func (s *glyphCacheShard) allocAlphaLocked(n int, trackLive bool) ([]byte, *glyphSlab) {
	if n <= 0 {
		return nil, nil
	}
	if n > glyphSlabMaxAlloc {
		return make([]byte, n), nil
	}
	if s.curSlab == nil || s.curSlab.used+n > len(s.curSlab.data) {
		if old := s.curSlab; old != nil {
			if old.liveBytes <= 0 {
				old.data = nil
			} else {
				s.pushSealedSlabLocked(old)
			}
		}
		slabCap := min(glyphSlabSize, max(int(s.maxBytes), 4096))
		if slabCap < n {
			slabCap = n
		}
		s.curSlab = &glyphSlab{data: make([]byte, slabCap)}
	}
	sl := s.curSlab
	off := sl.used
	sl.used = off + n
	if trackLive {
		sl.liveBytes += n
	}
	return sl.data[off : off+n : off+n], sl
}

// compactSlabLocked 将存活率低于25%的封存Slab中残留存活位图搬迁至新Slab并构造新只读glyphBitmap替换节点，彻底释放旧64KB幽灵内存
// 入参: sl 待压缩回收的封存Slab指针
func (s *glyphCacheShard) compactSlabLocked(sl *glyphSlab) {
	if sl == nil || !sl.sealed {
		return
	}
	s.unlinkSealedSlabLocked(sl)
	if sl.liveBytes > 0 {
		for node := s.head; node != nil; node = node.next {
			if node.slab != sl {
				continue
			}
			old := node.bm
			n := len(old.alpha)
			dst, newSlab := s.allocAlphaLocked(n, true)
			copy(dst, old.alpha)
			node.bm = &glyphBitmap{
				offsetX: old.offsetX,
				offsetY: old.offsetY,
				width:   old.width,
				height:  old.height,
				alpha:   dst,
			}
			node.slab = newSlab
		}
	}
	sl.liveBytes = 0
	sl.data = nil
}

// allocAlpha 从指定分片的64KB无指针Slab切分已清零的字形Alpha8切片以降低小对象堆碎片与GC扫描开销
// 入参: shard 分片索引, n 所需字节数
// 返回: []byte 长度为n且容量锁定为n的清零字节切片
func (c *GlyphCache) allocAlpha(shard, n int) []byte {
	if n <= 0 {
		return nil
	}
	if n > glyphSlabMaxAlloc {
		return make([]byte, n)
	}
	s := &c.shards[shard&(glyphCacheShards-1)]
	s.mu.Lock()
	out, _ := s.allocAlphaLocked(n, false)
	s.mu.Unlock()
	return out
}

// lookupShardChain 仅加一次分片读锁批量查询挂在该分片静态链表上的全部字形缓存键，降低高频字形批编译锁竞争
// 入参: shard 分片索引, head 链头批内下标, next 链节点next数组, keys 批内缓存键数组, out 命中位图输出数组
func (c *GlyphCache) lookupShardChain(shard int, head int8, next *[64]int8, keys *[64]glyphCacheKey, out *[64]*glyphBitmap) {
	s := &c.shards[shard]
	s.mu.RLock()
	items := s.items
	if items != nil {
		for idx := head; idx >= 0; idx = next[idx] {
			if node, ok := items[keys[idx]]; ok {
				if !node.referenced.Load() {
					node.referenced.Store(true)
				}
				out[idx] = node.bm
			}
		}
	}
	s.mu.RUnlock()
}

// Bytes 返回字形缓存当前估算占用的总字节数
// 返回: int64 当前缓存字节数
func (c *GlyphCache) Bytes() int64 {
	if c == nil {
		return 0
	}
	var sum int64
	for i := range glyphCacheShards {
		sum += c.shards[i].liveBytes.Load()
	}
	return sum
}

// get 从字形缓存仅加读锁查询键并无锁置位Clock引用标记
// 入参: k 字形缓存键
// 返回: *glyphBitmap 命中的只读位图, bool 是否命中
func (c *GlyphCache) get(k glyphCacheKey) (*glyphBitmap, bool) {
	s := &c.shards[glyphShardIndex(k)]
	s.mu.RLock()
	node, ok := s.items[k]
	if !ok {
		s.mu.RUnlock()
		return nil, false
	}
	if !node.referenced.Load() {
		node.referenced.Store(true)
	}
	bm := node.bm
	s.mu.RUnlock()
	return bm, true
}

// evictLocked 在持有分片写锁时按Second-Chance Clock LRU淘汰冷条目直至容下entryBytes，并压缩存活率低于25%的封存Slab释放幽灵内存
// 入参: entryBytes 待写入条目字节数
func (s *glyphCacheShard) evictLocked(entryBytes int64) {
	var toCompactBuf [4]*glyphSlab
	toCompact := toCompactBuf[:0]
	for s.curBytes+entryBytes > s.maxBytes && s.tail != nil {
		steps := len(s.items)
		for steps > 0 && s.tail.referenced.Load() {
			s.tail.referenced.Store(false)
			if s.tail != s.head {
				s.moveToFront(s.tail)
			}
			steps--
		}
		ev := s.tail
		s.removeNode(ev)
		delete(s.items, ev.key)
		s.curBytes -= ev.bytes
		s.pendingDelta -= ev.bytes
		if sl := ev.slab; sl != nil {
			ev.slab = nil
			sl.liveBytes -= len(ev.bm.alpha)
			if sl.sealed {
				if sl.liveBytes <= 0 {
					s.unlinkSealedSlabLocked(sl)
					sl.data = nil
				} else if sl.liveBytes*4 < len(sl.data) {
					toCompact = append(toCompact, sl)
				}
			}
		}
	}
	for _, sl := range toCompact {
		if sl.sealed && sl.liveBytes*4 < len(sl.data) {
			s.compactSlabLocked(sl)
		}
	}
}

// flushQuotaLocked 在分片局部增量达到阈值时批量刷新全局总字节数并更新本分片无乒乓计数字段
// 入参: c 所属字形缓存
func (s *glyphCacheShard) flushQuotaLocked(c *GlyphCache) {
	s.liveBytes.Store(s.curBytes)
	if s.pendingDelta >= glyphQuotaFlushThresh || s.pendingDelta <= -glyphQuotaFlushThresh {
		c.totalBytes.Add(s.pendingDelta)
		s.pendingDelta = 0
	}
}

// putFromScratch 在单次分片写锁内完成查重、无指针Slab分配、紧凑拷贝与Clock LRU写入，合并allocAlpha与put双重写锁
// 入参: k 字形缓存键, offX/offY 相对整像素偏移, tw/th 紧凑宽高, scratch 临时Alpha缓冲, scratchW 临时行宽, minX/minY/maxY 紧密边界, rowFirst/rowLast 每行非零起止列
// 返回: *glyphBitmap 最终生效的只读字形位图
func (c *GlyphCache) putFromScratch(k glyphCacheKey, offX, offY, tw, th int, scratch []byte, scratchW, minX, minY, maxY int, rowFirst, rowLast *[glyphCacheMaxDim]int16) *glyphBitmap {
	n := tw * th
	entryBytes := int64(n) + glyphEntryOverhead
	s := &c.shards[glyphShardIndex(k)]
	s.mu.Lock()
	if old, ok := s.items[k]; ok {
		old.referenced.Store(true)
		if old != s.head {
			s.moveToFront(old)
		}
		res := old.bm
		s.mu.Unlock()
		return res
	}
	if entryBytes > s.maxBytes {
		s.mu.Unlock()
		alpha := make([]byte, n)
		copyCompactGlyphRows(alpha, scratch, scratchW, minX, minY, maxY, tw, rowFirst, rowLast)
		return &glyphBitmap{offsetX: offX, offsetY: offY, width: tw, height: th, alpha: alpha}
	}
	s.evictLocked(entryBytes)
	alpha, sl := s.allocAlphaLocked(n, true)
	copyCompactGlyphRows(alpha, scratch, scratchW, minX, minY, maxY, tw, rowFirst, rowLast)
	bm := &glyphBitmap{offsetX: offX, offsetY: offY, width: tw, height: th, alpha: alpha}
	if s.items == nil {
		s.items = make(map[glyphCacheKey]*glyphCacheNode, 64)
	}
	node := &glyphCacheNode{key: k, bm: bm, slab: sl, bytes: entryBytes}
	s.items[k] = node
	s.pushFront(node)
	s.curBytes += entryBytes
	s.pendingDelta += entryBytes
	if sh := s.sealedHead; sh != nil && sh.liveBytes*4 < len(sh.data) {
		s.compactSlabLocked(sh)
	}
	s.flushQuotaLocked(c)
	s.mu.Unlock()
	return bm
}

// put 向字形缓存写入位图并在超出分片上限时按Second-Chance Clock LRU淘汰冷条目
// 入参: k 字形缓存键, bm 只读字形位图
// 返回: *glyphBitmap 最终生效的只读字形位图
func (c *GlyphCache) put(k glyphCacheKey, bm *glyphBitmap) *glyphBitmap {
	entryBytes := int64(len(bm.alpha)) + glyphEntryOverhead
	s := &c.shards[glyphShardIndex(k)]
	s.mu.Lock()
	if old, ok := s.items[k]; ok {
		old.referenced.Store(true)
		if old != s.head {
			s.moveToFront(old)
		}
		res := old.bm
		s.mu.Unlock()
		return res
	}
	if entryBytes > s.maxBytes {
		s.mu.Unlock()
		return bm
	}
	s.evictLocked(entryBytes)
	if s.items == nil {
		s.items = make(map[glyphCacheKey]*glyphCacheNode, 64)
	}
	node := &glyphCacheNode{key: k, bm: bm, bytes: entryBytes}
	s.items[k] = node
	s.pushFront(node)
	s.curBytes += entryBytes
	s.pendingDelta += entryBytes
	s.flushQuotaLocked(c)
	s.mu.Unlock()
	return bm
}

// pushFront 将新节点插入分片LRU双向链表表头
// 入参: n 缓存节点
func (s *glyphCacheShard) pushFront(n *glyphCacheNode) {
	n.prev = nil
	n.next = s.head
	if s.head != nil {
		s.head.prev = n
	} else {
		s.tail = n
	}
	s.head = n
}

// removeNode 从分片LRU双向链表摘除指定节点
// 入参: n 缓存节点
func (s *glyphCacheShard) removeNode(n *glyphCacheNode) {
	if n.prev != nil {
		n.prev.next = n.next
	} else {
		s.head = n.next
	}
	if n.next != nil {
		n.next.prev = n.prev
	} else {
		s.tail = n.prev
	}
	n.prev = nil
	n.next = nil
}

// moveToFront 将已有节点移动至分片LRU双向链表表头
// 入参: n 缓存节点
func (s *glyphCacheShard) moveToFront(n *glyphCacheNode) {
	s.removeNode(n)
	s.pushFront(n)
}
