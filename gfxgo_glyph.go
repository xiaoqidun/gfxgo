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
	"image"
	"image/color"
	"math"
	"sync"
	"sync/atomic"
)

// 字形Alpha8位图缓存的分片数、默认容量、尺寸阈值与线性矩阵量化倍率常量
const (
	glyphCacheShards       = 16
	defaultGlyphCacheBytes = 16 << 20
	glyphCacheMaxDim       = 256
	glyphCacheMaxPixels    = 16384
	glyphMatQuantScale     = 4096.0
	glyphMatQuantLimit     = 5e5
	glyphEntryOverhead     = 96
)

// defaultGlyphCache 保存全局共享的16MiB默认字形缓存实例
var defaultGlyphCache = NewGlyphCache(defaultGlyphCacheBytes)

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
	bytes      int64
	prev       *glyphCacheNode
	next       *glyphCacheNode
	referenced atomic.Bool
}

// glyphCacheShard 管理单个并发分片的读写锁哈希索引、侵入式Clock LRU链表与内存上限
type glyphCacheShard struct {
	mu       sync.RWMutex
	items    map[glyphCacheKey]*glyphCacheNode
	head     *glyphCacheNode
	tail     *glyphCacheNode
	curBytes int64
	maxBytes int64
}

// GlyphCache 提供并发安全、16分片有界Clock LRU的字形Alpha8位图缓存，读命中仅加读锁并支持1/4子像素定位精度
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
	perShard := max(maxBytes/glyphCacheShards, 4096)
	c := &GlyphCache{maxBytes: perShard * glyphCacheShards}
	for i := range glyphCacheShards {
		c.shards[i].maxBytes = perShard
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

// rasterizeGlyphBitmap 将已校验包围盒的字形轮廓解析光栅化并紧凑裁剪为只读Alpha8位图
// 入参: p 字形轮廓路径, subMat 子像素变换矩阵, pb 光栅包围盒, rule 填充规则, tol 平直容差, rawBuf 可选复用临时缓冲指针
// 返回: *glyphBitmap 紧凑裁剪后的只读字形位图
func rasterizeGlyphBitmap(p Path, subMat Matrix, pb image.Rectangle, rule FillRule, tol float64, rawBuf *[]byte) *glyphBitmap {
	w, h := pb.Dx(), pb.Dy()
	ras := acquireRasterizer(pb)
	ras.addPath(p, subMat, tol)
	need := w * h
	var raw []byte
	if rawBuf != nil {
		if cap(*rawBuf) < need {
			*rawBuf = make([]byte, need)
		}
		raw = (*rawBuf)[:need]
		clear(raw)
	} else {
		raw = make([]byte, need)
	}
	minX, minY, maxX, maxY := ras.sweepToAlphaMask(rule, raw, w, pb.Min, nil)
	releaseRasterizer(ras)
	if minX > maxX || minY > maxY {
		return &glyphBitmap{}
	}
	tw := maxX - minX + 1
	th := maxY - minY + 1
	var alpha []byte
	if tw == w && th == h && rawBuf == nil {
		alpha = raw
	} else {
		alpha = make([]byte, tw*th)
		for y := range th {
			srcOff := (minY+y)*w + minX
			copy(alpha[y*tw:(y+1)*tw], raw[srcOff:srcOff+tw])
		}
	}
	return &glyphBitmap{
		offsetX: pb.Min.X + minX,
		offsetY: pb.Min.Y + minY,
		width:   tw,
		height:  th,
		alpha:   alpha,
	}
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
		if px.A == 255 {
			spanW := draw.Max.X - draw.Min.X
			spanH := draw.Max.Y - draw.Min.Y
			dstOff := (draw.Min.Y-origin.Y)*dst.Stride + (draw.Min.X-origin.X)*4
			srcOff := (draw.Min.Y-y0)*bmW + (draw.Min.X - x0)
			simdBlitGlyphRectSolid(dst.Data[dstOff:], dst.Stride, alpha[srcOff:], bmW, px.R, px.G, px.B, spanW, spanH, dst.Opaque)
			return
		}
		for y := draw.Min.Y; y < draw.Max.Y; y++ {
			dRow := dst.Data[(y-origin.Y)*dst.Stride:]
			aRow := alpha[(y-y0)*bmW:]
			x := draw.Min.X
			for x < draw.Max.X {
				a := aRow[x-x0]
				if a == 0 {
					x++
					continue
				}
				if a == 255 {
					runStart := x
					x++
					for x < draw.Max.X && aRow[x-x0] == 255 {
						x++
					}
					blendSolidSpanRGBA8(dRow[(runStart-origin.X)*4:], px.R, px.G, px.B, px.A, 255, x-runStart)
					continue
				}
				blendPixelRGBA8(dRow[(x-origin.X)*4:], px.R, px.G, px.B, px.A, a, BlendNormal)
				x++
			}
		}
		return
	}
	tw := tileRect.Dx()
	for y := draw.Min.Y; y < draw.Max.Y; y++ {
		dRow := dst.Data[(y-origin.Y)*dst.Stride:]
		aRow := alpha[(y-y0)*bmW:]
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
				if mc < 255 {
					a = uint8(div255(uint32(a) * uint32(mc)))
					if a == 0 {
						continue
					}
				}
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
	fastMid := blend == BlendNormal && px.A == 255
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
			if mc == 255 && fastMid {
				simdBlitGlyphRectSolid(dRow[(midX0-origin.X)*4:], dst.Stride, aRow[midX0-x0:], bmW, px.R, px.G, px.B, midX1-midX0, 1, dst.Opaque)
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
		if s.curBytes > 0 {
			c.totalBytes.Add(-s.curBytes)
			s.curBytes = 0
		}
		s.items = nil
		s.head = nil
		s.tail = nil
		s.mu.Unlock()
	}
}

// Bytes 返回字形缓存当前估算占用的总字节数
// 返回: int64 当前缓存字节数
func (c *GlyphCache) Bytes() int64 {
	if c == nil {
		return 0
	}
	return c.totalBytes.Load()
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
		c.totalBytes.Add(-ev.bytes)
	}
	if s.items == nil {
		s.items = make(map[glyphCacheKey]*glyphCacheNode, 64)
	}
	node := &glyphCacheNode{key: k, bm: bm, bytes: entryBytes}
	s.items[k] = node
	s.pushFront(node)
	s.curBytes += entryBytes
	c.totalBytes.Add(entryBytes)
	s.mu.Unlock()
	return bm
}

// lookupOrRasterize 查询或按需解析光栅化单个字形的Alpha8覆盖率位图
// 入参: key 缓存键, linMat 线性2x2矩阵, subXY 打包1/4子像素相位, rule 填充规则, tol 曲线平直容差, outline 轮廓回调
// 返回: *glyphBitmap 字形位图（空轮廓为width=0）, bool 是否命中或成功光栅化（false表示超大字号需回退精确矢量路径）
func (c *GlyphCache) lookupOrRasterize(key glyphCacheKey, linMat Matrix, subXY uint8, rule FillRule, tol float64, outline GlyphOutlineFunc) (*glyphBitmap, bool) {
	return c.lookupOrRasterizeWithBuf(key, linMat, subXY, rule, tol, outline, nil)
}

// lookupOrRasterizeWithBuf 查询或按需解析光栅化单个字形的Alpha8位图，支持复用工作区临时raw缓冲消除miss堆分配
// 入参: key 缓存键, linMat 线性2x2矩阵, subXY 打包1/4子像素相位, rule 填充规则, tol 曲线平直容差, outline 轮廓回调, rawBuf 可选复用临时缓冲指针
// 返回: *glyphBitmap 字形位图（空轮廓为width=0）, bool 是否命中或成功光栅化
func (c *GlyphCache) lookupOrRasterizeWithBuf(key glyphCacheKey, linMat Matrix, subXY uint8, rule FillRule, tol float64, outline GlyphOutlineFunc, rawBuf *[]byte) (*glyphBitmap, bool) {
	if bm, ok := c.get(key); ok {
		return bm, true
	}
	if outline == nil {
		return &glyphBitmap{}, true
	}
	p, ok := outline(key.gid)
	if !ok || p.Empty() {
		return c.put(key, &glyphBitmap{}), true
	}
	subMat, pb, nonEmpty, cacheable := prepareGlyphRasterSpec(p, linMat, subXY)
	if !cacheable {
		return nil, false
	}
	if !nonEmpty {
		return c.put(key, &glyphBitmap{}), true
	}
	return c.put(key, rasterizeGlyphBitmap(p, subMat, pb, rule, tol, rawBuf)), true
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
