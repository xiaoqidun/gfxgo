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
	"math"
	"math/bits"
	"unsafe"
)

// simdHasAVX2与simdHasNEON标识当前CPU与操作系统是否启用AVX2或NEON纯Go汇编内核
var (
	simdHasAVX2 bool
	simdHasNEON bool
)

// flateWriteSeqsState 封装DEFLATE序列汇编热循环的输入查表指针与可恢复位流游标状态
type flateWriteSeqsState struct {
	buf           *byte
	bufPos        int
	bufLim        int
	acc           uint64
	nb            uint64
	seqs          *pngFlateLZSeq
	nSeq          int
	seqIdx        int
	lits          *byte
	litPos        int
	litRem        int
	litPack       *[256]uint32
	lenPack       *[256]uint64
	shortDistPack *[256]uint64
	distPack      *[30]uint64
}

// flateFastScanState 封装Level 1..3快速LZ77汇编扫描热循环的窗口、哈希表、输出缓冲与步进状态
type flateFastScanState struct {
	win           *byte
	head          *uint16
	seqs          *pngFlateLZSeq
	lits          *byte
	litFreq       *uint32
	distFreq      *uint32
	lenSym        *uint8
	distLo        *uint8
	distHi        *uint8
	pos           int
	limit         int
	bufEnd        int
	minCand       int
	nextEmit      int
	nSeq          int
	nLit          int
	pendingLit    int
	rowStride     int
	lastDist      int
	miss          uint32
	skipShift     uint32
	maxMiss       uint32
	shortMissStep uint32
	level         uint32
	_             uint32
}

// flateBucket4ScanState 封装Level 4..5 4路紧凑桶LZ77汇编扫描热循环的窗口、哈希表、输出缓冲与调优参数
type flateBucket4ScanState struct {
	win         *byte
	head        *uint16
	head3       *uint16
	seqs        *pngFlateLZSeq
	lits        *byte
	litFreq     *uint32
	distFreq    *uint32
	lenSym      *uint8
	distLo      *uint8
	distHi      *uint8
	pos         int
	limit       int
	bufEnd      int
	minCand     int
	nextEmit    int
	nSeq        int
	nLit        int
	pendingLit  int
	rowStride   int
	lastDist    int
	miss        uint32
	ways        uint32
	lazyWays    uint32
	maxLazy     uint32
	niceLen     uint32
	insertLimit uint32
}

// flateChainScanState 封装Level 6..9主链LZ77汇编扫描热循环的窗口、哈希链、输出缓冲与调优参数
type flateChainScanState struct {
	win               *byte
	head              *uint16
	head3             *uint16
	prev              *uint16
	seqs              *pngFlateLZSeq
	lits              *byte
	litFreq           *uint32
	distFreq          *uint32
	lenSym            *uint8
	distLo            *uint8
	distHi            *uint8
	pos               int
	limit             int
	bufEnd            int
	minCand           int
	nextEmit          int
	nSeq              int
	nLit              int
	pendingLit        int
	rowStride         int
	lastDist          int
	winBase           uint32
	miss              uint32
	maxChain          uint32
	lazyChain         uint32
	goodLen           uint32
	maxLazy           uint32
	niceLen           uint32
	insertLimit       uint32
	highEntropyThresh uint32
	_                 uint32
}

// flateDecodeFastState 封装DEFLATE Huffman汇编快路径解码热循环的输入、输出、位缓冲与查表状态
type flateDecodeFastState struct {
	in      *byte
	inPos   int
	inLim   int
	out     *byte
	outPos  int
	outLim  int
	outMin  int
	hist    uint64
	bits    uint64
	nbits   uint64
	litTab  *uint32
	distTab *uint32
	status  int
	litMask uint64
}

// boxBlurHAlpha4Args 封装4行并行Alpha8水平盒式模糊SIMD内核的行指针、累加器与步进参数
type boxBlurHAlpha4Args struct {
	dst     [4]*byte
	add     [4]*byte
	sub     [4]*byte
	sums    [4]uint32
	count   int
	addStep int
	subStep int
	half    uint32
	mul32   uint32
}

// colorMatrixKernel 保存按列预打包的5x4双精度色彩矩阵向量与透明零像素常量，供SIMD内核逐像素无损执行
type colorMatrixKernel struct {
	col0   [4]float64
	col1   [4]float64
	col2   [4]float64
	col3   [4]float64
	col4   [4]float64
	col0s  [4]float64
	col1s  [4]float64
	col2s  [4]float64
	off1   [4]float64
	zeroPx uint32
}

// twoCircleRadialSpanParams 封装双圆径向渐变扫描行向量化所需的预计算二次方程与延展背景参数
type twoCircleRadialSpanParams struct {
	c0x, c0y float64
	dx, dy   float64
	r0, dr   float64
	r0Sq     float64
	a        float64
	m0, m3   float64
	extStart uint32
	extEnd   uint32
	hasBg    uint32
	bgPx     uint32
}

// sweepGradSpanParams 封装扫描角渐变有理逼近atan2 SIMD内核的预计算常量、延展模式与步进参数
type sweepGradSpanParams struct {
	m0       float64
	m3       float64
	startAng float64
	invSpan  float64
	invPer   float64
	bgPx     uint32
	reverse  uint32
	spread   uint32
	extStart uint32
	extEnd   uint32
	hasBg    uint32
}

// glyphBlitItem 描述单个已裁剪待贴图字形的目标像素指针、掩码指针、掩码跨度与裁剪尺寸，供批贴图SIMD内核单次调用复用常量
type glyphBlitItem struct {
	dst         *byte
	alpha       *byte
	alphaStride int
	w           int
	h           int
}

// simdAdler32UpdateGeneric 以纯Go 8字节展开延迟取模增量更新Adler-32校验和
// 入参: adler 当前校验和, p 待累加字节切片
// 返回: uint32 更新后校验和
func simdAdler32UpdateGeneric(adler uint32, p []byte) uint32 {
	s1, s2 := adler&0xffff, adler>>16
	for len(p) > 0 {
		var q []byte
		if len(p) > pngAdlerNMax {
			p, q = p[:pngAdlerNMax], p[pngAdlerNMax:]
		}
		for len(p) >= 8 {
			s1 += uint32(p[0])
			s2 += s1
			s1 += uint32(p[1])
			s2 += s1
			s1 += uint32(p[2])
			s2 += s1
			s1 += uint32(p[3])
			s2 += s1
			s1 += uint32(p[4])
			s2 += s1
			s1 += uint32(p[5])
			s2 += s1
			s1 += uint32(p[6])
			s2 += s1
			s1 += uint32(p[7])
			s2 += s1
			p = p[8:]
		}
		for _, x := range p {
			s1 += uint32(x)
			s2 += s1
		}
		s1 %= pngAdlerMod
		s2 %= pngAdlerMod
		p = q
	}
	return s2<<16 | s1
}

// simdPackRGBAtoRGB24Generic 以纯Go将count个4字节RGBA像素紧凑打包为3字节RGB24序列
// 入参: dst 输出RGB24切片, src 源RGBA切片, count 像素数
func simdPackRGBAtoRGB24Generic(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	n := count * 4
	_ = src[n-1]
	_ = dst[count*3-1]
	di := 0
	si := 0
	for ; si+16 <= n; si += 16 {
		dst[di], dst[di+1], dst[di+2] = src[si], src[si+1], src[si+2]
		dst[di+3], dst[di+4], dst[di+5] = src[si+4], src[si+5], src[si+6]
		dst[di+6], dst[di+7], dst[di+8] = src[si+8], src[si+9], src[si+10]
		dst[di+9], dst[di+10], dst[di+11] = src[si+12], src[si+13], src[si+14]
		di += 12
	}
	for ; si < n; si += 4 {
		dst[di], dst[di+1], dst[di+2] = src[si], src[si+1], src[si+2]
		di += 3
	}
}

// simdPackRGBAtoGray8Generic 以纯Go将count个4字节灰度RGBA像素的R通道紧凑打包为8位灰度序列
// 入参: dst 输出Gray8切片, src 源RGBA切片, count 像素数
func simdPackRGBAtoGray8Generic(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	n := count * 4
	_ = src[n-1]
	_ = dst[count-1]
	di := 0
	si := 0
	for ; si+32 <= n; si += 32 {
		dst[di] = src[si]
		dst[di+1] = src[si+4]
		dst[di+2] = src[si+8]
		dst[di+3] = src[si+12]
		dst[di+4] = src[si+16]
		dst[di+5] = src[si+20]
		dst[di+6] = src[si+24]
		dst[di+7] = src[si+28]
		di += 8
	}
	for ; si < n; si += 4 {
		dst[di] = src[si]
		di++
	}
}

// simdUnpackGray8ToRGBA8Generic 以纯Go将count个8位灰度字节展开为不透明RGBA8像素行
// 入参: dst 目标RGBA8切片, src 源Gray8切片, count 像素数
func simdUnpackGray8ToRGBA8Generic(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	_ = src[count-1]
	_ = dst[count*4-1]
	do := 0
	i := 0
	for ; i+4 <= count; i += 4 {
		v0 := uint32(src[i])
		v1 := uint32(src[i+1])
		v2 := uint32(src[i+2])
		v3 := uint32(src[i+3])
		p0 := v0 | v0<<8 | v0<<16 | 0xFF000000
		p1 := v1 | v1<<8 | v1<<16 | 0xFF000000
		p2 := v2 | v2<<8 | v2<<16 | 0xFF000000
		p3 := v3 | v3<<8 | v3<<16 | 0xFF000000
		binary.LittleEndian.PutUint64(dst[do:], uint64(p0)|uint64(p1)<<32)
		binary.LittleEndian.PutUint64(dst[do+8:], uint64(p2)|uint64(p3)<<32)
		do += 16
	}
	for ; i < count; i++ {
		v := uint32(src[i])
		binary.LittleEndian.PutUint32(dst[do:], v|v<<8|v<<16|0xFF000000)
		do += 4
	}
}

// simdFlateSlideHashGeneric 以纯Go饱和减法将16位DEFLATE哈希表偏移整体滑移shift字节
// 入参: tbl 待滑移哈希表切片, shift 滑窗字节数
func simdFlateSlideHashGeneric(tbl []uint16, shift uint16) {
	n := len(tbl)
	if n == 0 || shift == 0 {
		return
	}
	_ = tbl[n-1]
	i := 0
	for ; i+8 <= n; i += 8 {
		for k := range 8 {
			v := tbl[i+k]
			if v > shift {
				tbl[i+k] = v - shift
			} else {
				tbl[i+k] = 0
			}
		}
	}
	for ; i < n; i++ {
		if tbl[i] > shift {
			tbl[i] -= shift
		} else {
			tbl[i] = 0
		}
	}
}

// simdPNGRowNoneSADGeneric 计算PNG None滤波行有符号字节绝对值之和并支持limit提前剪枝
// 入参: cur 当前行字节切片, limit 剪枝阈值
// 返回: uint32 累计SAD(达到或超过limit时提前返回)
func simdPNGRowNoneSADGeneric(cur []byte, limit uint32) uint32 {
	var sad uint32
	for _, b := range cur {
		v := int32(int8(b))
		m := v >> 31
		sad += uint32((v ^ m) - m)
		if sad >= limit {
			return sad
		}
	}
	return sad
}

// simdPNGFilterSubUpSADGeneric 计算PNG Sub或Up差分滤波并累计带提前剪枝的SAD
// 入参: dst 输出差分切片, cur 当前切片, ref 参考切片(左或上), limit 剪枝阈值
// 返回: uint32 累计SAD(达到或超过limit时提前返回)
func simdPNGFilterSubUpSADGeneric(dst, cur, ref []byte, limit uint32) uint32 {
	n := len(cur)
	if n == 0 {
		return 0
	}
	_ = dst[n-1]
	_ = ref[n-1]
	var sad uint32
	for i := range n {
		d := cur[i] - ref[i]
		dst[i] = d
		v := int32(int8(d))
		m := v >> 31
		sad += uint32((v ^ m) - m)
		if sad >= limit {
			return sad
		}
	}
	return sad
}

// simdPNGFilterAvgFirstSADGeneric 计算PNG首行Average滤波(up=0)并累计带提前剪枝的SAD
// 入参: dst 输出差分切片, cur 当前切片, left 左参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD(达到或超过limit时提前返回)
func simdPNGFilterAvgFirstSADGeneric(dst, cur, left []byte, limit uint32) uint32 {
	n := len(cur)
	if n == 0 {
		return 0
	}
	_ = dst[n-1]
	_ = left[n-1]
	var sad uint32
	for i := range n {
		d := cur[i] - (left[i] >> 1)
		dst[i] = d
		v := int32(int8(d))
		m := v >> 31
		sad += uint32((v ^ m) - m)
		if sad >= limit {
			return sad
		}
	}
	return sad
}

// simdPNGFilterAvgSADGeneric 计算PNG Average滤波并累计带提前剪枝的SAD
// 入参: dst 输出差分切片, cur 当前切片, left 左参考切片, up 上参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD(达到或超过limit时提前返回)
func simdPNGFilterAvgSADGeneric(dst, cur, left, up []byte, limit uint32) uint32 {
	n := len(cur)
	if n == 0 {
		return 0
	}
	_ = dst[n-1]
	_ = left[n-1]
	_ = up[n-1]
	var sad uint32
	for i := range n {
		d := cur[i] - byte((uint16(left[i])+uint16(up[i]))>>1)
		dst[i] = d
		v := int32(int8(d))
		m := v >> 31
		sad += uint32((v ^ m) - m)
		if sad >= limit {
			return sad
		}
	}
	return sad
}

// simdPNGFilterPaethSADGeneric 计算PNG Paeth滤波并累计带提前剪枝的SAD
// 入参: dst 输出差分切片, cur 当前切片, left 左参考切片, up 上参考切片, upLeft 左上参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD(达到或超过limit时提前返回)
func simdPNGFilterPaethSADGeneric(dst, cur, left, up, upLeft []byte, limit uint32) uint32 {
	n := len(cur)
	if n == 0 {
		return 0
	}
	_ = dst[n-1]
	_ = left[n-1]
	_ = up[n-1]
	_ = upLeft[n-1]
	var sad uint32
	for i := range n {
		d := cur[i] - paethPredictor(left[i], up[i], upLeft[i])
		dst[i] = d
		v := int32(int8(d))
		m := v >> 31
		sad += uint32((v ^ m) - m)
		if sad >= limit {
			return sad
		}
	}
	return sad
}

// simdFillSolid32Generic 以纯Go倍增拷贝将count个32位像素写入目标切片
// 入参: dst 目标字节切片, px 打包32位像素, count 像素数
func simdFillSolid32Generic(dst []byte, px uint32, count int) {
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

// simdBlendSolidSpanGeneric 以纯Go SWAR对连续RGBA8像素执行预乘纯色SrcOver合成
// 入参: dst 目标行字节切片, sr 缩放后红, sg 缩放后绿, sb 缩放后蓝, sa 缩放后透明度, count 像素数
func simdBlendSolidSpanGeneric(dst []byte, sr, sg, sb, sa uint8, count int) {
	if count <= 0 {
		return
	}
	n := count * 4
	_ = dst[n-1]
	cr, cg, cb, ca := uint32(sr), uint32(sg), uint32(sb), uint32(sa)
	inv := 255 - ca
	if cr <= ca && cg <= ca && cb <= ca {
		srcRB := cr | cb<<16
		srcGA := cg | ca<<16
		srcRB64 := uint64(srcRB) | uint64(srcRB)<<32
		srcGA64 := uint64(srcGA) | uint64(srcGA)<<32
		inv64 := uint64(inv)
		const mask64 = uint64(0x00FF00FF00FF00FF)
		const bias64 = uint64(0x0080008000800080)
		i := 0
		for ; i+8 <= n; i += 8 {
			d := binary.LittleEndian.Uint64(dst[i:])
			rb := (d&mask64)*inv64 + bias64
			rb = ((rb + ((rb >> 8) & mask64)) >> 8) & mask64
			ga := ((d>>8)&mask64)*inv64 + bias64
			ga = ((ga + ((ga >> 8) & mask64)) >> 8) & mask64
			binary.LittleEndian.PutUint64(dst[i:], (srcRB64+rb)|((srcGA64+ga)<<8))
		}
		if i < n {
			d := binary.LittleEndian.Uint32(dst[i:])
			rb := (d&0x00FF00FF)*inv + 0x00800080
			rb = ((rb + ((rb >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF
			ga := ((d>>8)&0x00FF00FF)*inv + 0x00800080
			ga = ((ga + ((ga >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF
			binary.LittleEndian.PutUint32(dst[i:], (srcRB+rb)|((srcGA+ga)<<8))
		}
		return
	}
	for i := 0; i < n; i += 4 {
		dst[i] = uint8(min(255, cr+div255(uint32(dst[i])*inv)))
		dst[i+1] = uint8(min(255, cg+div255(uint32(dst[i+1])*inv)))
		dst[i+2] = uint8(min(255, cb+div255(uint32(dst[i+2])*inv)))
		dst[i+3] = uint8(min(255, ca+div255(uint32(dst[i+3])*inv)))
	}
}

// simdBlitGlyphSolidGeneric 以纯Go精确div255将不透明纯色字形Alpha8覆盖率行合成到RGBA8目标行
// 入参: dst 目标RGBA8行切片, alpha 覆盖率行切片, r/g/b 源不透明RGB, count 像素数, dstOpaque 目标表面是否已知全不透明
func simdBlitGlyphSolidGeneric(dst, alpha []byte, r, g, b uint8, count int, dstOpaque bool) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	_ = alpha[count-1]
	sr, sg, sb := uint32(r), uint32(g), uint32(b)
	px32 := sr | sg<<8 | sb<<16 | 0xFF000000
	if dstOpaque {
		if sr == 0 && sg == 0 && sb == 0 {
			for i := range count {
				a := uint32(alpha[i])
				if a == 0 {
					continue
				}
				o := i * 4
				if a == 255 {
					binary.LittleEndian.PutUint32(dst[o:], 0xFF000000)
					continue
				}
				inv := 255 - a
				dst[o] = uint8(div255(uint32(dst[o]) * inv))
				dst[o+1] = uint8(div255(uint32(dst[o+1]) * inv))
				dst[o+2] = uint8(div255(uint32(dst[o+2]) * inv))
				dst[o+3] = 255
			}
			return
		}
		for i := range count {
			a := uint32(alpha[i])
			if a == 0 {
				continue
			}
			o := i * 4
			if a == 255 {
				binary.LittleEndian.PutUint32(dst[o:], px32)
				continue
			}
			inv := 255 - a
			dst[o] = uint8(div255(uint32(dst[o])*inv) + div255(sr*a))
			dst[o+1] = uint8(div255(uint32(dst[o+1])*inv) + div255(sg*a))
			dst[o+2] = uint8(div255(uint32(dst[o+2])*inv) + div255(sb*a))
			dst[o+3] = 255
		}
		return
	}
	for i := range count {
		a := uint32(alpha[i])
		if a == 0 {
			continue
		}
		o := i * 4
		if a == 255 {
			binary.LittleEndian.PutUint32(dst[o:], px32)
			continue
		}
		inv := 255 - a
		dst[o] = uint8(div255(uint32(dst[o])*inv) + div255(sr*a))
		dst[o+1] = uint8(div255(uint32(dst[o+1])*inv) + div255(sg*a))
		dst[o+2] = uint8(div255(uint32(dst[o+2])*inv) + div255(sb*a))
		dst[o+3] = uint8(div255(uint32(dst[o+3])*inv) + a)
	}
}

// simdBlitGlyphRectSolidGeneric 以纯Go逐行将不透明纯色字形2D矩形Alpha8覆盖率合成到RGBA8目标表面
// 入参: dst 目标矩形左上角切片, dstStride 目标行字节跨度, alpha 源矩形左上角切片, alphaStride 源行字节跨度, r/g/b 源不透明RGB, w 宽度, h 高度, dstOpaque 目标表面是否已知全不透明
func simdBlitGlyphRectSolidGeneric(dst []byte, dstStride int, alpha []byte, alphaStride int, r, g, b uint8, w, h int, dstOpaque bool) {
	if w <= 0 || h <= 0 {
		return
	}
	for y := range h {
		simdBlitGlyphSolidGeneric(dst[y*dstStride:], alpha[y*alphaStride:], r, g, b, w, dstOpaque)
	}
}

// simdBlitGlyphRectAlphaGeneric 以纯Go逐行将半透明预乘纯色字形2D矩形Alpha8覆盖率按SrcOver合成到RGBA8目标表面
// 入参: dst 目标矩形左上角切片, dstStride 目标行字节跨度, alpha 源矩形左上角切片, alphaStride 源行字节跨度, sr/sg/sb/sa 源预乘RGBA, w 宽度, h 高度
func simdBlitGlyphRectAlphaGeneric(dst []byte, dstStride int, alpha []byte, alphaStride int, sr, sg, sb, sa uint8, w, h int) {
	if w <= 0 || h <= 0 || sa == 0 {
		return
	}
	r32, g32, b32, a32 := uint32(sr), uint32(sg), uint32(sb), uint32(sa)
	for y := range h {
		dRow := dst[y*dstStride:]
		aRow := alpha[y*alphaStride:]
		for x := range w {
			a := uint32(aRow[x])
			if a == 0 {
				continue
			}
			ca := div255(a32 * a)
			if ca == 0 {
				continue
			}
			cr := div255(r32 * a)
			cg := div255(g32 * a)
			cb := div255(b32 * a)
			inv := 255 - ca
			o := x * 4
			dRow[o] = uint8(min(255, cr+div255(uint32(dRow[o])*inv)))
			dRow[o+1] = uint8(min(255, cg+div255(uint32(dRow[o+1])*inv)))
			dRow[o+2] = uint8(min(255, cb+div255(uint32(dRow[o+2])*inv)))
			dRow[o+3] = uint8(min(255, ca+div255(uint32(dRow[o+3])*inv)))
		}
	}
}

// simdBlitGlyphRunSolidGeneric 以纯Go批量将多个已裁剪不透明纯色字形矩形合成到RGBA8目标表面
// 入参: items 待贴图字形项切片, dstStride 目标行字节跨度, r/g/b 源不透明RGB, dstOpaque 目标表面是否已知全不透明
func simdBlitGlyphRunSolidGeneric(items []glyphBlitItem, dstStride int, r, g, b uint8, dstOpaque bool) {
	for i := range items {
		it := items[i]
		if it.w <= 0 || it.h <= 0 {
			continue
		}
		dst := unsafe.Slice(it.dst, (it.h-1)*dstStride+it.w*4)
		alpha := unsafe.Slice(it.alpha, (it.h-1)*it.alphaStride+it.w)
		simdBlitGlyphRectSolidGeneric(dst, dstStride, alpha, it.alphaStride, r, g, b, it.w, it.h, dstOpaque)
	}
}

// simdBlendPremulRowGeneric 以纯Go将预乘RGBA8源行按不透明度opByte以SrcOver合成至目标行
// 入参: dst 目标行切片, src 源行切片, count 像素数, opByte 缩放透明度[1..255]
func simdBlendPremulRowGeneric(dst, src []byte, count int, opByte uint32) {
	if count <= 0 || opByte == 0 {
		return
	}
	n := count * 4
	_ = dst[n-1]
	_ = src[n-1]
	if opByte == 255 {
		for i := 0; i < n; i += 4 {
			s := binary.LittleEndian.Uint32(src[i:])
			sa := s >> 24
			if sa == 0 {
				continue
			}
			if sa == 255 {
				binary.LittleEndian.PutUint32(dst[i:], s)
				continue
			}
			sr, sg, sb := s&0xFF, (s>>8)&0xFF, (s>>16)&0xFF
			inv := 255 - sa
			dst[i] = uint8(min(255, sr+div255(uint32(dst[i])*inv)))
			dst[i+1] = uint8(min(255, sg+div255(uint32(dst[i+1])*inv)))
			dst[i+2] = uint8(min(255, sb+div255(uint32(dst[i+2])*inv)))
			dst[i+3] = uint8(min(255, sa+div255(uint32(dst[i+3])*inv)))
		}
		return
	}
	for i := 0; i < n; i += 4 {
		s := binary.LittleEndian.Uint32(src[i:])
		sa := s >> 24
		if sa == 0 {
			continue
		}
		psa := div255(sa * opByte)
		if psa == 0 {
			continue
		}
		psr := div255((s & 0xFF) * opByte)
		psg := div255(((s >> 8) & 0xFF) * opByte)
		psb := div255(((s >> 16) & 0xFF) * opByte)
		inv := 255 - psa
		dst[i] = uint8(min(255, psr+div255(uint32(dst[i])*inv)))
		dst[i+1] = uint8(min(255, psg+div255(uint32(dst[i+1])*inv)))
		dst[i+2] = uint8(min(255, psb+div255(uint32(dst[i+2])*inv)))
		dst[i+3] = uint8(min(255, psa+div255(uint32(dst[i+3])*inv)))
	}
}

// simdResampleHorizBilinearU16Generic 以纯Go执行14位定点2-tap紧凑双线性水平卷积输出uint16行
// 入参: sRow 源RGBA8行, taps 长度为outN的12B紧凑采样权重数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizBilinearU16Generic(sRow []byte, taps []horizBilinearTap, hRow [][4]uint16, outN int) {
	if outN <= 0 {
		return
	}
	_ = taps[outN-1]
	_ = hRow[outN-1]
	for xi := range outN {
		t := taps[xi]
		p0 := uint64(binary.LittleEndian.Uint32(sRow[int(t.i0)*4:]))
		p1 := uint64(binary.LittleEndian.Uint32(sRow[int(t.i1)*4:]))
		w0, w1 := uint64(t.w0), uint64(t.w1)
		rb := (((p0&0x00FF)|((p0&0x00FF0000)<<16))*w0 + ((p1&0x00FF)|((p1&0x00FF0000)<<16))*w1 + fixedHorizHalf64) >> fixedHorizShift
		ga := ((((p0>>8)&0x00FF)|((p0&0xFF000000)<<8))*w0 + (((p1>>8)&0x00FF)|((p1&0xFF000000)<<8))*w1 + fixedHorizHalf64) >> fixedHorizShift
		hRow[xi] = [4]uint16{uint16(rb), uint16(ga), uint16(rb >> 32), uint16(ga >> 32)}
	}
}

// simdWriteVertFixedRowGeneric 以纯Go执行14位定点垂直卷积并输出连续RGBA8行
// 入参: dRow 目标RGBA8行, tapRows 垂直采样行切片数组, tapW 定点权重数组, nTaps 采样行数, outW 输出宽度, forceOpaque 是否强制输出不透明Alpha
func simdWriteVertFixedRowGeneric(dRow []byte, tapRows [][][4]uint16, tapW []uint32, nTaps, outW int, forceOpaque bool) {
	if outW <= 0 || nTaps <= 0 {
		return
	}
	_ = dRow[outW*4-1]
	for xi := range outW {
		var r, g, b, a uint32
		for k := range nTaps {
			q := tapRows[k][xi]
			w := tapW[k]
			r += uint32(q[0]) * w
			g += uint32(q[1]) * w
			b += uint32(q[2]) * w
			if !forceOpaque {
				a += uint32(q[3]) * w
			}
		}
		av := uint32(0xFF000000)
		if !forceOpaque {
			av = ((a + fixedVertHalf) >> fixedVertShift) << 24
		}
		c := ((r + fixedVertHalf) >> fixedVertShift) |
			(((g + fixedVertHalf) >> fixedVertShift) << 8) |
			(((b + fixedVertHalf) >> fixedVertShift) << 16) | av
		binary.LittleEndian.PutUint32(dRow[xi*4:], c)
	}
}

// simdExtractRGBAMCU420OpaqueGeneric 以纯Go从16x16不透明RGBA区域提取JPEG 4:2:0亮度与色度块
// 入参: pix 宏块左上角首像素起始切片, stride 行字节跨度, yBlocks 4个Y块, cb/cr 色度块
func simdExtractRGBAMCU420OpaqueGeneric(pix []byte, stride int, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	for by := range 8 {
		row0 := pix[by*2*stride : by*2*stride+64]
		row1 := pix[(by*2+1)*stride : (by*2+1)*stride+64]
		ybRow := (by >> 2) * 2
		localY0 := (by & 3) * 16
		localY1 := localY0 + 8
		cbOff := by * 8
		for bx := range 8 {
			o := bx * 8
			r00, g00, b00 := row0[o], row0[o+1], row0[o+2]
			r10, g10, b10 := row0[o+4], row0[o+5], row0[o+6]
			r01, g01, b01 := row1[o], row1[o+1], row1[o+2]
			r11, g11, b11 := row1[o+4], row1[o+5], row1[o+6]
			bi := ybRow + (bx >> 2)
			lx := (bx & 3) * 2
			yBlocks[bi][localY0+lx] = (jpegYR[r00] + jpegYG[g00] + jpegYB[b00]) >> 16
			yBlocks[bi][localY0+lx+1] = (jpegYR[r10] + jpegYG[g10] + jpegYB[b10]) >> 16
			yBlocks[bi][localY1+lx] = (jpegYR[r01] + jpegYG[g01] + jpegYB[b01]) >> 16
			yBlocks[bi][localY1+lx+1] = (jpegYR[r11] + jpegYG[g11] + jpegYB[b11]) >> 16
			cbSum := jpegCbR[r00] + jpegCbG[g00] + jpegCbBCrR[b00] +
				jpegCbR[r10] + jpegCbG[g10] + jpegCbBCrR[b10] +
				jpegCbR[r01] + jpegCbG[g01] + jpegCbBCrR[b01] +
				jpegCbR[r11] + jpegCbG[g11] + jpegCbBCrR[b11]
			crSum := jpegCbBCrR[r00] + jpegCrG[g00] + jpegCrB[b00] +
				jpegCbBCrR[r10] + jpegCrG[g10] + jpegCrB[b10] +
				jpegCbBCrR[r01] + jpegCrG[g01] + jpegCrB[b01] +
				jpegCbBCrR[r11] + jpegCrG[g11] + jpegCrB[b11]
			cb[cbOff+bx] = clampJPEGChroma((cbSum + (1 << 17)) >> 18)
			cr[cbOff+bx] = clampJPEGChroma((crSum + (1 << 17)) >> 18)
		}
	}
}

// simdJPEGFDCTLLMGeneric 以纯Go执行13位定点Loeffler-Ligtenberg-Moschytz 8x8整数FDCT
// 入参: b 8x8电平平移像素块指针（就地变换）
func simdJPEGFDCTLLMGeneric(b *[64]int32) {
	const (
		fix0298 = 2446
		fix0390 = 3196
		fix0541 = 4433
		fix0765 = 6270
		fix0899 = 7373
		fix1175 = 9633
		fix1501 = 12299
		fix1847 = 15137
		fix1961 = 16069
		fix2053 = 16819
		fix2562 = 20995
		fix3072 = 25172
	)
	for i := 0; i < 64; i += 8 {
		tmp0 := b[i+0] + b[i+7]
		tmp7 := b[i+0] - b[i+7]
		tmp1 := b[i+1] + b[i+6]
		tmp6 := b[i+1] - b[i+6]
		tmp2 := b[i+2] + b[i+5]
		tmp5 := b[i+2] - b[i+5]
		tmp3 := b[i+3] + b[i+4]
		tmp4 := b[i+3] - b[i+4]
		tmp10 := tmp0 + tmp3
		tmp13 := tmp0 - tmp3
		tmp11 := tmp1 + tmp2
		tmp12 := tmp1 - tmp2
		b[i+0] = (tmp10 + tmp11) << 2
		b[i+4] = (tmp10 - tmp11) << 2
		z1 := (tmp12 + tmp13) * fix0541
		b[i+2] = (z1 + tmp13*fix0765 + (1 << 10)) >> 11
		b[i+6] = (z1 - tmp12*fix1847 + (1 << 10)) >> 11
		z1 = tmp4 + tmp7
		z2 := tmp5 + tmp6
		z3 := tmp4 + tmp6
		z4 := tmp5 + tmp7
		z5 := (z3 + z4) * fix1175
		tmp4 *= fix0298
		tmp5 *= fix2053
		tmp6 *= fix3072
		tmp7 *= fix1501
		z1 *= -fix0899
		z2 *= -fix2562
		z3 *= -fix1961
		z4 *= -fix0390
		z3 += z5
		z4 += z5
		b[i+7] = (tmp4 + z1 + z3 + (1 << 10)) >> 11
		b[i+5] = (tmp5 + z2 + z4 + (1 << 10)) >> 11
		b[i+3] = (tmp6 + z2 + z3 + (1 << 10)) >> 11
		b[i+1] = (tmp7 + z1 + z4 + (1 << 10)) >> 11
	}
	for i := range 8 {
		tmp0 := b[i+0] + b[i+56]
		tmp7 := b[i+0] - b[i+56]
		tmp1 := b[i+8] + b[i+48]
		tmp6 := b[i+8] - b[i+48]
		tmp2 := b[i+16] + b[i+40]
		tmp5 := b[i+16] - b[i+40]
		tmp3 := b[i+24] + b[i+32]
		tmp4 := b[i+24] - b[i+32]
		tmp10 := tmp0 + tmp3
		tmp13 := tmp0 - tmp3
		tmp11 := tmp1 + tmp2
		tmp12 := tmp1 - tmp2
		b[i+0] = (tmp10 + tmp11 + 2) >> 2
		b[i+32] = (tmp10 - tmp11 + 2) >> 2
		z1 := (tmp12 + tmp13) * fix0541
		b[i+16] = (z1 + tmp13*fix0765 + (1 << 14)) >> 15
		b[i+48] = (z1 - tmp12*fix1847 + (1 << 14)) >> 15
		z1 = tmp4 + tmp7
		z2 := tmp5 + tmp6
		z3 := tmp4 + tmp6
		z4 := tmp5 + tmp7
		z5 := (z3 + z4) * fix1175
		tmp4 *= fix0298
		tmp5 *= fix2053
		tmp6 *= fix3072
		tmp7 *= fix1501
		z1 *= -fix0899
		z2 *= -fix2562
		z3 *= -fix1961
		z4 *= -fix0390
		z3 += z5
		z4 += z5
		b[i+56] = (tmp4 + z1 + z3 + (1 << 14)) >> 15
		b[i+40] = (tmp5 + z2 + z4 + (1 << 14)) >> 15
		b[i+24] = (tmp6 + z2 + z3 + (1 << 14)) >> 15
		b[i+8] = (tmp7 + z1 + z4 + (1 << 14)) >> 15
	}
}

// simdRGBAAllOpaqueGeneric 以纯Go 8像素uint64展开检查RGBA行内全部像素Alpha是否为255
// 入参: row 4字节对齐的RGBA像素行字节切片
// 返回: bool 是否全不透明
func simdRGBAAllOpaqueGeneric(row []byte) bool {
	n := len(row) &^ 3
	const alphaMask64 = uint64(0xFF000000FF000000)
	i := 0
	for ; i+32 <= n; i += 32 {
		a := binary.LittleEndian.Uint64(row[i:]) &
			binary.LittleEndian.Uint64(row[i+8:]) &
			binary.LittleEndian.Uint64(row[i+16:]) &
			binary.LittleEndian.Uint64(row[i+24:])
		if a&alphaMask64 != alphaMask64 {
			return false
		}
	}
	for ; i+8 <= n; i += 8 {
		if binary.LittleEndian.Uint64(row[i:])&alphaMask64 != alphaMask64 {
			return false
		}
	}
	for ; i < n; i += 4 {
		if row[i+3] != 255 {
			return false
		}
	}
	return true
}

// simdJPEGFDCTQuantZigZagGeneric 以纯Go融合FDCT、无除法量化与ZigZag重排并产出64-bit ZigZag非零位图
// 入参: raw 8x8电平平移像素块, qt 量化表, zz ZigZag序量化输出块
// 返回: uint64 64-bit ZigZag序非零位图
func simdJPEGFDCTQuantZigZagGeneric(raw *[64]int32, qt *jpegQuantTable, zz *[64]int16) uint64 {
	simdJPEGFDCTLLM(raw)
	var nat [64]int16
	natMask := simdJPEGQuantizeNatural(raw, &qt.natHalf, &qt.natRecip, &nat)
	dc := int16(quantizeJPEGDC(raw[0], qt))
	zz[0] = dc
	var nzMask uint64
	if dc != 0 {
		nzMask = 1
	}
	acMask := natMask &^ 1
	for acMask != 0 {
		idx := bits.TrailingZeros64(acMask)
		acMask &= acMask - 1
		k := jpegZigZagPos[idx]
		zz[k] = nat[idx]
		nzMask |= uint64(1) << k
	}
	return nzMask
}

// simdJPEGQuantizeNaturalGeneric 以纯Go按自然序无除法量化8x8块并同步产出64-bit非零位图
// 入参: raw 8x8 FDCT系数块, half 自然序半步长表, recip 自然序32位倒数表, dst 自然序int16量化输出
// 返回: uint64 64-bit自然序非零位图
func simdJPEGQuantizeNaturalGeneric(raw *[64]int32, half *[64]int32, recip *[64]uint32, dst *[64]int16) uint64 {
	var mask uint64
	for i := range 64 {
		v := raw[i]
		s := v >> 31
		av := (v ^ s) - s
		h := half[i]
		if av < h {
			dst[i] = 0
			continue
		}
		q := int32((uint64(av+h) * uint64(recip[i])) >> 32)
		if q > 1023 {
			q = 1023
		}
		dst[i] = int16((q ^ s) - s)
		if q != 0 {
			mask |= uint64(1) << uint(i)
		}
	}
	return mask
}

// simdYCbCr444RowToRGBAGeneric 以纯Go精确查表将4:4:4/4:4:0行转换为不透明RGBA8行
// 入参: dst 目标RGBA8行, yRow 亮度行, cbRow Cb行, crRow Cr行, count 像素数
func simdYCbCr444RowToRGBAGeneric(dst, yRow, cbRow, crRow []byte, count int) {
	if count <= 0 {
		return
	}
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	_ = yRow[count-1]
	_ = cbRow[count-1]
	_ = crRow[count-1]
	_ = dst[count*4-1]
	x, do := 0, 0
	for ; x+4 <= count; x += 4 {
		cb0, cr0 := cbRow[x], crRow[x]
		cb1, cr1 := cbRow[x+1], crRow[x+1]
		cb2, cr2 := cbRow[x+2], crRow[x+2]
		cb3, cr3 := cbRow[x+3], crRow[x+3]
		p0 := ycbcrPixelPack(yRow[x], crRTab[cr0], cbGTab[cb0]+crGTab[cr0], cbBTab[cb0])
		p1 := ycbcrPixelPack(yRow[x+1], crRTab[cr1], cbGTab[cb1]+crGTab[cr1], cbBTab[cb1])
		p2 := ycbcrPixelPack(yRow[x+2], crRTab[cr2], cbGTab[cb2]+crGTab[cr2], cbBTab[cb2])
		p3 := ycbcrPixelPack(yRow[x+3], crRTab[cr3], cbGTab[cb3]+crGTab[cr3], cbBTab[cb3])
		binary.LittleEndian.PutUint64(dst[do:], uint64(p0)|uint64(p1)<<32)
		binary.LittleEndian.PutUint64(dst[do+8:], uint64(p2)|uint64(p3)<<32)
		do += 16
	}
	for ; x < count; x++ {
		cb, cr := cbRow[x], crRow[x]
		binary.LittleEndian.PutUint32(dst[do:], ycbcrPixelPack(yRow[x], crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		do += 4
	}
}

// simdYCbCr42xRowToRGBAGeneric 以纯Go精确查表将4:2:0/4:2:2单行色度对转换为不透明RGBA8行
// 入参: dst 目标RGBA8行(pairs*8字节), yRow 亮度行(pairs*2字节), cbRow Cb行(pairs字节), crRow Cr行(pairs字节), pairs 色度对数
func simdYCbCr42xRowToRGBAGeneric(dst, yRow, cbRow, crRow []byte, pairs int) {
	if pairs <= 0 {
		return
	}
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	_ = yRow[pairs*2-1]
	_ = cbRow[pairs-1]
	_ = crRow[pairs-1]
	_ = dst[pairs*8-1]
	x, do := 0, 0
	for pi := range pairs {
		cb, cr := cbRow[pi], crRow[pi]
		crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
		p0 := ycbcrPixelPack(yRow[x], crR, cbcrG, cbB)
		p1 := ycbcrPixelPack(yRow[x+1], crR, cbcrG, cbB)
		binary.LittleEndian.PutUint64(dst[do:], uint64(p0)|uint64(p1)<<32)
		x += 2
		do += 8
	}
}

// simdYCbCr420DualRowToRGBAGeneric 以纯Go精确查表将4:2:0双行共享色度对转换为两行不透明RGBA8
// 入参: dst0 偶行RGBA8, dst1 奇行RGBA8, yRow0 偶行亮度, yRow1 奇行亮度, cbRow 共享Cb行, crRow 共享Cr行, pairs 色度对数
func simdYCbCr420DualRowToRGBAGeneric(dst0, dst1, yRow0, yRow1, cbRow, crRow []byte, pairs int) {
	if pairs <= 0 {
		return
	}
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	_ = yRow0[pairs*2-1]
	_ = yRow1[pairs*2-1]
	_ = cbRow[pairs-1]
	_ = crRow[pairs-1]
	_ = dst0[pairs*8-1]
	_ = dst1[pairs*8-1]
	x, do := 0, 0
	for pi := range pairs {
		cb, cr := cbRow[pi], crRow[pi]
		crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
		p00 := ycbcrPixelPack(yRow0[x], crR, cbcrG, cbB)
		p01 := ycbcrPixelPack(yRow0[x+1], crR, cbcrG, cbB)
		p10 := ycbcrPixelPack(yRow1[x], crR, cbcrG, cbB)
		p11 := ycbcrPixelPack(yRow1[x+1], crR, cbcrG, cbB)
		binary.LittleEndian.PutUint64(dst0[do:], uint64(p00)|uint64(p01)<<32)
		binary.LittleEndian.PutUint64(dst1[do:], uint64(p10)|uint64(p11)<<32)
		x += 2
		do += 8
	}
}

// simdJPEGMCU420ToRGBAGeneric 以纯Go转换16x16的4:2:0 MCU至不透明RGBA8像素块
// 入参: dst 目标MCU左上角起始切片, stride 行跨度, yBlk 四个8x8亮度块, cbBlk/crBlk 8x8色度块
func simdJPEGMCU420ToRGBAGeneric(dst []byte, stride int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8) {
	_ = dst[15*stride+63]
	var y0, y1 [16]byte
	for cy := range 8 {
		ySub := (cy >> 2) * 2
		yRowInBlk := (cy & 3) * 16
		copy(y0[:8], yBlk[ySub][yRowInBlk:yRowInBlk+8])
		copy(y0[8:], yBlk[ySub+1][yRowInBlk:yRowInBlk+8])
		copy(y1[:8], yBlk[ySub][yRowInBlk+8:yRowInBlk+16])
		copy(y1[8:], yBlk[ySub+1][yRowInBlk+8:yRowInBlk+16])
		d0 := dst[(cy*2)*stride : (cy*2)*stride+64]
		d1 := dst[(cy*2+1)*stride : (cy*2+1)*stride+64]
		simdYCbCr420DualRowToRGBAGeneric(d0, d1, y0[:], y1[:], cbBlk[cy*8:cy*8+8], crBlk[cy*8:cy*8+8], 8)
	}
}

// simdMipmap2x2RGBA8Generic 以纯Go精确计算2x2像素盒式平均降采样((a+b+c+d+2)>>2)
// 入参: dst 输出RGBA8行, r0 偶数源行, r1 奇数源行, count 输出像素数
func simdMipmap2x2RGBA8Generic(dst, r0, r1 []byte, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	_ = r0[count*8-1]
	_ = r1[count*8-1]
	for x := range count {
		so := x * 8
		do := x * 4
		dst[do] = uint8((uint32(r0[so]) + uint32(r0[so+4]) + uint32(r1[so]) + uint32(r1[so+4]) + 2) >> 2)
		dst[do+1] = uint8((uint32(r0[so+1]) + uint32(r0[so+5]) + uint32(r1[so+1]) + uint32(r1[so+5]) + 2) >> 2)
		dst[do+2] = uint8((uint32(r0[so+2]) + uint32(r0[so+6]) + uint32(r1[so+2]) + uint32(r1[so+6]) + 2) >> 2)
		dst[do+3] = uint8((uint32(r0[so+3]) + uint32(r0[so+7]) + uint32(r1[so+3]) + uint32(r1[so+7]) + 2) >> 2)
	}
}

// simdMipmap2x1RGBA8Generic 以纯Go精确计算水平2x1像素平均降采样((a+b+1)>>1)
// 入参: dst 输出RGBA8行, src 源行, count 输出像素数
func simdMipmap2x1RGBA8Generic(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	_ = src[count*8-1]
	for x := range count {
		so := x * 8
		do := x * 4
		dst[do] = uint8((uint32(src[so]) + uint32(src[so+4]) + 1) >> 1)
		dst[do+1] = uint8((uint32(src[so+1]) + uint32(src[so+5]) + 1) >> 1)
		dst[do+2] = uint8((uint32(src[so+2]) + uint32(src[so+6]) + 1) >> 1)
		dst[do+3] = uint8((uint32(src[so+3]) + uint32(src[so+7]) + 1) >> 1)
	}
}

// simdMipmap1x2RGBA8Generic 以纯Go精确计算垂直1x2像素平均降采样((a+b+1)>>1)
// 入参: dst 输出RGBA8行, r0 偶数源行, r1 奇数源行, count 输出像素数
func simdMipmap1x2RGBA8Generic(dst, r0, r1 []byte, count int) {
	if count <= 0 {
		return
	}
	n := count * 4
	_ = dst[n-1]
	_ = r0[n-1]
	_ = r1[n-1]
	for i := range n {
		dst[i] = uint8((uint32(r0[i]) + uint32(r1[i]) + 1) >> 1)
	}
}

// simdResampleHorizMultiU16Generic 以纯Go SWAR执行任意多tap非负14位定点水平卷积并输出16位定点RGBA行
// 入参: sRow 源RGBA8行, taps 采样权重数组, tapOff 偏移数组, tapLen 长度数组, hRow 输出16位定点RGBA行, outN 输出像素数
func simdResampleHorizMultiU16Generic(sRow []byte, taps []axisTap, tapOff, tapLen []int, hRow [][4]uint16, outN int) {
	if outN <= 0 {
		return
	}
	_ = hRow[outN-1]
	for xi := range outN {
		off := tapOff[xi]
		n := tapLen[xi]
		if n == 2 {
			t0, t1 := taps[off], taps[off+1]
			p0 := uint64(binary.LittleEndian.Uint32(sRow[t0.idx*4:]))
			p1 := uint64(binary.LittleEndian.Uint32(sRow[t1.idx*4:]))
			w0, w1 := uint64(t0.wi), uint64(t1.wi)
			rb := (((p0&0x00FF)|((p0&0x00FF0000)<<16))*w0 + ((p1&0x00FF)|((p1&0x00FF0000)<<16))*w1 + fixedHorizHalf64) >> fixedHorizShift
			ga := ((((p0>>8)&0x00FF)|((p0&0xFF000000)<<8))*w0 + (((p1>>8)&0x00FF)|((p1&0xFF000000)<<8))*w1 + fixedHorizHalf64) >> fixedHorizShift
			hRow[xi] = [4]uint16{uint16(rb), uint16(ga), uint16(rb >> 32), uint16(ga >> 32)}
			continue
		}
		var rb, ga uint64
		for _, tap := range taps[off : off+n] {
			p := uint64(binary.LittleEndian.Uint32(sRow[tap.idx*4:]))
			w := uint64(tap.wi)
			rb += ((p & 0x00FF) | ((p & 0x00FF0000) << 16)) * w
			ga += (((p >> 8) & 0x00FF) | ((p & 0xFF000000) << 8)) * w
		}
		rb = (rb + fixedHorizHalf64) >> fixedHorizShift
		ga = (ga + fixedHorizHalf64) >> fixedHorizShift
		hRow[xi] = [4]uint16{uint16(rb), uint16(ga), uint16(rb >> 32), uint16(ga >> 32)}
	}
}

// simdBlendPremulBg16x16Generic 以纯Go将16x16预乘RGBA8宏块与背景色单遍融合写入紧凑1024字节缓冲
// 入参: dst 目标1024字节缓冲, src 宏块左上角起点切片, stride 源行跨度, bgRGB 打包背景色, white 是否纯白背景
func simdBlendPremulBg16x16Generic(dst, src []byte, stride int, bgRGB uint32, white bool) {
	_ = dst[1023]
	_ = src[15*stride+63]
	bgR, bgG, bgB := bgRGB&0xFF, (bgRGB>>8)&0xFF, (bgRGB>>16)&0xFF
	for row := range 16 {
		sRow := src[row*stride : row*stride+64]
		dRow := dst[row*64 : row*64+64]
		if white {
			for o := 0; o < 64; o += 4 {
				inv := uint32(255 - sRow[o+3])
				dRow[o] = byte(min(255, uint32(sRow[o])+inv))
				dRow[o+1] = byte(min(255, uint32(sRow[o+1])+inv))
				dRow[o+2] = byte(min(255, uint32(sRow[o+2])+inv))
				dRow[o+3] = 255
			}
			continue
		}
		for o := 0; o < 64; o += 4 {
			inv := uint32(255 - sRow[o+3])
			dRow[o] = byte(min(255, uint32(sRow[o])+div255(bgR*inv)))
			dRow[o+1] = byte(min(255, uint32(sRow[o+1])+div255(bgG*inv)))
			dRow[o+2] = byte(min(255, uint32(sRow[o+2])+div255(bgB*inv)))
			dRow[o+3] = 255
		}
	}
}

// simdBlendNRGBABg16x16Generic 以纯Go将16x16非预乘NRGBA8宏块按背景色融合或标准预乘写入紧凑1024字节缓冲
// 入参: dst 目标1024字节缓冲, src 宏块左上角起点切片, stride 源行跨度, bgRGB 打包背景色, hasBg 是否启用背景色
func simdBlendNRGBABg16x16Generic(dst, src []byte, stride int, bgRGB uint32, hasBg bool) {
	_ = dst[1023]
	_ = src[15*stride+63]
	bg := jpegBgSpec{
		enabled: hasBg,
		white:   hasBg && (bgRGB&0xFFFFFF) == 0xFFFFFF,
		r:       bgRGB & 0xFF,
		g:       (bgRGB >> 8) & 0xFF,
		b:       (bgRGB >> 16) & 0xFF,
	}
	for row := range 16 {
		sRow := src[row*stride : row*stride+64]
		dRow := dst[row*64 : row*64+64]
		for o := 0; o < 64; o += 4 {
			r, g, b := blendNRGBAPixelWithBg(sRow[o], sRow[o+1], sRow[o+2], sRow[o+3], bg)
			dRow[o], dRow[o+1], dRow[o+2], dRow[o+3] = r, g, b, 255
		}
	}
}

// simdBlendSolidSpanModeGeneric 以纯Go免反预乘除法8-bit整数对连续RGBA8像素执行Multiply/Screen/Darken/Lighten纯色混合
// 入参: dst 目标行起始切片, sr/sg/sb/sa 已按覆盖率缩放的预乘源纯色通道, count 像素数, mode 混合模式
func simdBlendSolidSpanModeGeneric(dst []byte, sr, sg, sb, sa uint8, count int, mode BlendMode) {
	if count <= 0 || sa == 0 {
		return
	}
	n := count * 4
	_ = dst[n-1]
	cr, cg, cb, ca := uint32(sr), uint32(sg), uint32(sb), uint32(sa)
	if cr > ca || cg > ca || cb > ca {
		for i := 0; i < n; i += 4 {
			blendPixelRGBA8(dst[i:], sr, sg, sb, sa, 255, mode)
		}
		return
	}
	srcPx := cr | cg<<8 | cb<<16 | ca<<24
	switch mode {
	case BlendMultiply:
		invS := 255 - ca
		for i := 0; i < n; i += 4 {
			da := uint32(dst[i+3])
			if da == 0 {
				binary.LittleEndian.PutUint32(dst[i:], srcPx)
				continue
			}
			dr, dg, db := uint32(dst[i]), uint32(dst[i+1]), uint32(dst[i+2])
			if dr > da || dg > da || db > da {
				blendPixelRGBA8(dst[i:], sr, sg, sb, sa, 255, mode)
				continue
			}
			invD := 255 - da
			dst[i] = uint8(div255(cr*invD + dr*invS + cr*dr))
			dst[i+1] = uint8(div255(cg*invD + dg*invS + cg*dg))
			dst[i+2] = uint8(div255(cb*invD + db*invS + cb*db))
			dst[i+3] = uint8(ca + da - div255(ca*da))
		}
	case BlendScreen:
		for i := 0; i < n; i += 4 {
			da := uint32(dst[i+3])
			if da == 0 {
				binary.LittleEndian.PutUint32(dst[i:], srcPx)
				continue
			}
			dr, dg, db := uint32(dst[i]), uint32(dst[i+1]), uint32(dst[i+2])
			if dr > da || dg > da || db > da {
				blendPixelRGBA8(dst[i:], sr, sg, sb, sa, 255, mode)
				continue
			}
			dst[i] = uint8(cr + dr - div255(cr*dr))
			dst[i+1] = uint8(cg + dg - div255(cg*dg))
			dst[i+2] = uint8(cb + db - div255(cb*db))
			dst[i+3] = uint8(ca + da - div255(ca*da))
		}
	case BlendDarken:
		for i := 0; i < n; i += 4 {
			da := uint32(dst[i+3])
			if da == 0 {
				binary.LittleEndian.PutUint32(dst[i:], srcPx)
				continue
			}
			dr, dg, db := uint32(dst[i]), uint32(dst[i+1]), uint32(dst[i+2])
			if dr > da || dg > da || db > da {
				blendPixelRGBA8(dst[i:], sr, sg, sb, sa, 255, mode)
				continue
			}
			dst[i] = uint8(cr + dr - div255(max(cr*da, dr*ca)))
			dst[i+1] = uint8(cg + dg - div255(max(cg*da, dg*ca)))
			dst[i+2] = uint8(cb + db - div255(max(cb*da, db*ca)))
			dst[i+3] = uint8(ca + da - div255(ca*da))
		}
	case BlendLighten:
		for i := 0; i < n; i += 4 {
			da := uint32(dst[i+3])
			if da == 0 {
				binary.LittleEndian.PutUint32(dst[i:], srcPx)
				continue
			}
			dr, dg, db := uint32(dst[i]), uint32(dst[i+1]), uint32(dst[i+2])
			if dr > da || dg > da || db > da {
				blendPixelRGBA8(dst[i:], sr, sg, sb, sa, 255, mode)
				continue
			}
			dst[i] = uint8(cr + dr - div255(min(cr*da, dr*ca)))
			dst[i+1] = uint8(cg + dg - div255(min(cg*da, dg*ca)))
			dst[i+2] = uint8(cb + db - div255(min(cb*da, db*ca)))
			dst[i+3] = uint8(ca + da - div255(ca*da))
		}
	default:
		for i := 0; i < n; i += 4 {
			blendPixelRGBA8(dst[i:], sr, sg, sb, sa, 255, mode)
		}
	}
}

// simdBlendRowModeGeneric 以纯Go对RGBA8预乘行执行支持opByte的12种高频混合模式合成
// 入参: dst 目标行, src 源行, count 像素数, opByte 透明度缩放[1..255], mode 混合模式
func simdBlendRowModeGeneric(dst, src []byte, count int, opByte uint32, mode BlendMode) {
	if count <= 0 || opByte == 0 {
		return
	}
	n := count * 4
	_ = dst[n-1]
	_ = src[n-1]
	skipZero := blendPreservesZeroSrc(mode)
	for i := 0; i < n; i += 4 {
		sa := uint32(src[i+3])
		if skipZero && sa == 0 {
			continue
		}
		var cr, cg, cb, ca uint32
		if opByte == 255 {
			cr, cg, cb, ca = uint32(src[i]), uint32(src[i+1]), uint32(src[i+2]), sa
		} else {
			cr = div255(uint32(src[i]) * opByte)
			cg = div255(uint32(src[i+1]) * opByte)
			cb = div255(uint32(src[i+2]) * opByte)
			ca = div255(sa * opByte)
		}
		if !blendPackedRGBA8Pure(dst[i:], cr, cg, cb, ca, mode) {
			blendPixelRGBA8(dst[i:], src[i], src[i+1], src[i+2], src[i+3], uint8(opByte), mode)
		}
	}
}

// simdFlateMatchLenGeneric 以纯Go 8字节XOR与TrailingZeros64计算两段切片最长公共前缀长度
// 入参: a 历史起始切片, b 当前起始切片, maxLen 最大比较长度
// 返回: int 公共前缀长度
func simdFlateMatchLenGeneric(a, b []byte, maxLen int) int {
	n := 0
	for n+8 <= maxLen {
		diff := binary.LittleEndian.Uint64(a[n:]) ^ binary.LittleEndian.Uint64(b[n:])
		if diff != 0 {
			return n + bits.TrailingZeros64(diff)>>3
		}
		n += 8
	}
	for n < maxLen && a[n] == b[n] {
		n++
	}
	return n
}

// paethPredictorBranchless 以纯位运算无分支实现RFC 2083 6.6 Paeth预测器
// 入参: a 左像素通道, b 上像素通道, c 左上像素通道
// 返回: byte 预测字节
func paethPredictorBranchless(a, b, c byte) byte {
	ia, ib, ic := int32(a), int32(b), int32(c)
	pa := ib - ic
	ma := pa >> 31
	pa = (pa ^ ma) - ma
	pb := ia - ic
	mb := pb >> 31
	pb = (pb ^ mb) - mb
	pc := ia + ib - ic - ic
	mc := pc >> 31
	pc = (pc ^ mc) - mc
	m1 := (pc - pb) >> 31
	bc := ib ^ ((ib ^ ic) & m1)
	minBC := pb ^ ((pb ^ pc) & m1)
	m2 := (minBC - pa) >> 31
	return byte(ia ^ ((ia ^ bc) & m2))
}

// simdPNGUnfilterUpGeneric 以纯Go执行PNG Up行原地逆滤波
// 入参: cur 当前行切片, prev 上一行切片
func simdPNGUnfilterUpGeneric(cur, prev []byte) {
	n := len(cur)
	if n == 0 {
		return
	}
	_ = prev[n-1]
	i := 0
	for ; i+4 <= n; i += 4 {
		cur[i] += prev[i]
		cur[i+1] += prev[i+1]
		cur[i+2] += prev[i+2]
		cur[i+3] += prev[i+3]
	}
	for ; i < n; i++ {
		cur[i] += prev[i]
	}
}

// simdPNGUnfilterSubGeneric 以纯Go执行PNG Sub行原地逆滤波
// 入参: cur 当前行切片, bpp 每像素字节数
func simdPNGUnfilterSubGeneric(cur []byte, bpp int) {
	n := len(cur)
	if n <= bpp {
		return
	}
	_ = cur[n-1]
	switch bpp {
	case 4:
		a0, a1, a2, a3 := cur[0], cur[1], cur[2], cur[3]
		i := 4
		for ; i+4 <= n; i += 4 {
			a0 += cur[i]
			a1 += cur[i+1]
			a2 += cur[i+2]
			a3 += cur[i+3]
			cur[i], cur[i+1], cur[i+2], cur[i+3] = a0, a1, a2, a3
		}
		for ; i < n; i++ {
			cur[i] += cur[i-4]
		}
	case 3:
		a0, a1, a2 := cur[0], cur[1], cur[2]
		i := 3
		for ; i+3 <= n; i += 3 {
			a0 += cur[i]
			a1 += cur[i+1]
			a2 += cur[i+2]
			cur[i], cur[i+1], cur[i+2] = a0, a1, a2
		}
		for ; i < n; i++ {
			cur[i] += cur[i-3]
		}
	default:
		for i := bpp; i < n; i++ {
			cur[i] += cur[i-bpp]
		}
	}
}

// simdPNGUnfilterAvgGeneric 以纯Go执行PNG Average行原地逆滤波
// 入参: cur 当前行切片, prev 上一行切片(与cur等长), bpp 每像素字节数
func simdPNGUnfilterAvgGeneric(cur, prev []byte, bpp int) {
	n := len(cur)
	if n == 0 {
		return
	}
	_ = prev[n-1]
	head := min(bpp, n)
	for i := range head {
		cur[i] += prev[i] >> 1
	}
	if n <= bpp {
		return
	}
	switch bpp {
	case 4:
		a0, a1, a2, a3 := cur[0], cur[1], cur[2], cur[3]
		i := 4
		for ; i+4 <= n; i += 4 {
			a0 = cur[i] + byte((uint16(a0)+uint16(prev[i]))>>1)
			a1 = cur[i+1] + byte((uint16(a1)+uint16(prev[i+1]))>>1)
			a2 = cur[i+2] + byte((uint16(a2)+uint16(prev[i+2]))>>1)
			a3 = cur[i+3] + byte((uint16(a3)+uint16(prev[i+3]))>>1)
			cur[i], cur[i+1], cur[i+2], cur[i+3] = a0, a1, a2, a3
		}
		for ; i < n; i++ {
			cur[i] += byte((uint16(cur[i-4]) + uint16(prev[i])) >> 1)
		}
	case 3:
		a0, a1, a2 := cur[0], cur[1], cur[2]
		i := 3
		for ; i+3 <= n; i += 3 {
			a0 = cur[i] + byte((uint16(a0)+uint16(prev[i]))>>1)
			a1 = cur[i+1] + byte((uint16(a1)+uint16(prev[i+1]))>>1)
			a2 = cur[i+2] + byte((uint16(a2)+uint16(prev[i+2]))>>1)
			cur[i], cur[i+1], cur[i+2] = a0, a1, a2
		}
		for ; i < n; i++ {
			cur[i] += byte((uint16(cur[i-3]) + uint16(prev[i])) >> 1)
		}
	default:
		for i := bpp; i < n; i++ {
			cur[i] += byte((uint16(cur[i-bpp]) + uint16(prev[i])) >> 1)
		}
	}
}

// simdPNGUnfilterPaethGeneric 以纯Go无分支算术版Paeth执行PNG Paeth行原地逆滤波
// 入参: cur 当前行切片, prev 上一行切片(与cur等长), bpp 每像素字节数
func simdPNGUnfilterPaethGeneric(cur, prev []byte, bpp int) {
	n := len(cur)
	if n == 0 {
		return
	}
	_ = prev[n-1]
	head := min(bpp, n)
	for i := range head {
		cur[i] += prev[i]
	}
	for i := bpp; i < n; i++ {
		cur[i] += paethPredictorBranchless(cur[i-bpp], prev[i], prev[i-bpp])
	}
}

// simdFillLinearGradSpanOpaqueGeneric 以纯Go按16.16定点步进查表填充不透明线性渐变Span
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, tf 初始定点位置, dtf 步进增量, count 像素数
func simdFillLinearGradSpanOpaqueGeneric(dst []byte, lut *[1024]uint32, tf, dtf int32, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	off := 0
	for range count {
		idx := tf >> 16
		tf += dtf
		if idx < 0 {
			idx = 0
		} else if idx > 1023 {
			idx = 1023
		}
		binary.LittleEndian.PutUint32(dst[off:], lut[idx])
		off += 4
	}
}

// clampByte32 将[0..255]范围单精度浮点舍入钳位至uint8
// 入参: v 缩放后通道值
// 返回: uint8 量化字节
func clampByte32(v float32) uint8 {
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(v + 0.5)
}

// simdFillLinearColorSpanRGBA8Generic 使用纯Go回退按线性差分步进写出预乘RGBA8颜色Span
// 入参: dst 目标RGBA8起始切片, r0/g0/b0/a0 255缩放起始预乘通道, dr/dg/db/da 单像素步进增量, count 像素数
func simdFillLinearColorSpanRGBA8Generic(dst []byte, r0, g0, b0, a0, dr, dg, db, da float32, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	r, g, b, a := r0, g0, b0, a0
	off := 0
	for range count {
		dst[off] = clampByte32(r)
		dst[off+1] = clampByte32(g)
		dst[off+2] = clampByte32(b)
		dst[off+3] = clampByte32(a)
		r += dr
		g += dg
		b += db
		a += da
		off += 4
	}
}

// simdFillLinearGradSpanSpreadGeneric 以纯Go按32位定点周期掩码/镜像查表填充Repeat/Reflect线性渐变Span
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, phase 初始相位, dphase 单像素相位增量, reflect 是否镜像反射, count 像素数
func simdFillLinearGradSpanSpreadGeneric(dst []byte, lut *[1024]uint32, phase, dphase uint32, reflect bool, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	off := 0
	p := phase
	if !reflect {
		for range count {
			idx := (uint64(p)*1023 + (uint64(1) << 31)) >> 32
			binary.LittleEndian.PutUint32(dst[off:], lut[idx])
			p += dphase
			off += 4
		}
		return
	}
	for range count {
		mask := uint32(int32(p) >> 31)
		mir := (p ^ mask) & 0x7FFFFFFF
		idx := (uint64(mir)*1023 + (uint64(1) << 30)) >> 31
		binary.LittleEndian.PutUint32(dst[off:], lut[idx])
		p += dphase
		off += 4
	}
}

// simdFillRadialGradSpanSpreadGeneric 以纯Go计算同心圆Repeat/Reflect径向渐变Span
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, rx/ry 初始相对中心坐标, m0/m3 步进增量, invPeriod 半径与周期联合倒数, reflect 是否镜像反射, count 像素数
func simdFillRadialGradSpanSpreadGeneric(dst []byte, lut *[1024]uint32, rx, ry, m0, m3, invPeriod float64, reflect bool, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	off := 0
	for range count {
		d := math.Sqrt(rx*rx+ry*ry) * invPeriod
		rx += m0
		ry += m3
		var m float64
		if !reflect {
			m = d - math.Floor(d)
		} else {
			h := d * 0.5
			t2 := (h - math.Floor(h)) * 2.0
			if t2 > 1 {
				m = 2 - t2
			} else {
				m = t2
			}
		}
		idx := min(max(int(m*1023.0+0.5), 0), 1023)
		binary.LittleEndian.PutUint32(dst[off:], lut[idx])
		off += 4
	}
}

// simdFillSweepGradSpanGeneric 以纯Go使用math.Atan2精确填充扫描角渐变Span
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, p 扫描角渐变参数, lx/ly 初始相对圆心坐标, count 像素数
func simdFillSweepGradSpanGeneric(dst []byte, lut *[1024]uint32, p *sweepGradSpanParams, lx, ly float64, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	const twoPi = 2 * math.Pi
	off := 0
	for range count {
		ang := math.Atan2(ly, lx) - p.startAng
		lx += p.m0
		ly += p.m3
		if p.reverse != 0 {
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
		t := ang * p.invSpan
		var px uint32
		if (t < 0 && p.extStart == 0) || (t > 1 && p.extEnd == 0) {
			if p.hasBg != 0 {
				px = p.bgPx
			}
		} else {
			var m float64
			switch p.spread {
			case 1:
				v := t * p.invPer
				m = v - math.Floor(v)
			case 2:
				h := t * p.invPer * 0.5
				t2 := (h - math.Floor(h)) * 2.0
				if t2 > 1 {
					m = 2 - t2
				} else {
					m = t2
				}
			default:
				if t < 0 {
					m = 0
				} else if t > 1 {
					m = 1
				} else {
					m = t
				}
			}
			idx := min(max(int(m*1023.0+0.5), 0), 1023)
			px = lut[idx]
		}
		binary.LittleEndian.PutUint32(dst[off:], px)
		off += 4
	}
}

// simdResampleHorizGray8BilinearU16Generic 以纯Go执行Gray8双线性14位定点水平卷积并输出16位定点RGBA行
// 入参: sRow 8位灰度源行, taps 12B紧凑采样权重数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizGray8BilinearU16Generic(sRow []byte, taps []horizBilinearTap, hRow [][4]uint16, outN int) {
	if outN <= 0 {
		return
	}
	_ = taps[outN-1]
	_ = hRow[outN-1]
	for xi := range outN {
		t := taps[xi]
		v := uint16((uint32(sRow[t.i0])*uint32(t.w0) + uint32(sRow[t.i1])*uint32(t.w1) + fixedHorizHalf) >> fixedHorizShift)
		hRow[xi] = [4]uint16{v, v, v, 255 << 8}
	}
}

// simdResampleHorizGray8MultiU16Generic 以纯Go执行Gray8多tap非负14位定点水平卷积并输出16位定点RGBA行
// 入参: sRow 8位灰度源行, taps 权重数组, tapOff 偏移数组, tapLen 长度数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizGray8MultiU16Generic(sRow []byte, taps []axisTap, tapOff, tapLen []int, hRow [][4]uint16, outN int) {
	if outN <= 0 {
		return
	}
	_ = tapOff[outN-1]
	_ = tapLen[outN-1]
	_ = hRow[outN-1]
	for xi := range outN {
		off := tapOff[xi]
		n := tapLen[xi]
		var acc uint32
		for _, tap := range taps[off : off+n] {
			acc += uint32(sRow[tap.idx]) * uint32(tap.wi)
		}
		v := uint16((acc + fixedHorizHalf) >> fixedHorizShift)
		hRow[xi] = [4]uint16{v, v, v, 255 << 8}
	}
}

// simdResampleHorizCubicI16Generic 以纯Go执行RGBA8双三次4-tap有符号14位定点水平卷积并输出6位小数有符号int16行
// 入参: sRow 源RGBA8行, taps 24B紧凑双三次采样权重数组, hRow 输出有符号int16行, outN 输出像素数
func simdResampleHorizCubicI16Generic(sRow []byte, taps []horizCubicTap, hRow [][4]int16, outN int) {
	if outN <= 0 {
		return
	}
	_ = taps[outN-1]
	_ = hRow[outN-1]
	for xi := range outN {
		t := taps[xi]
		o0, o1, o2, o3 := t.i0*4, t.i1*4, t.i2*4, t.i3*4
		w0, w1, w2, w3 := int32(t.w0), int32(t.w1), int32(t.w2), int32(t.w3)
		r := (int32(sRow[o0])*w0 + int32(sRow[o1])*w1 + int32(sRow[o2])*w2 + int32(sRow[o3])*w3 + 128) >> 8
		g := (int32(sRow[o0+1])*w0 + int32(sRow[o1+1])*w1 + int32(sRow[o2+1])*w2 + int32(sRow[o3+1])*w3 + 128) >> 8
		b := (int32(sRow[o0+2])*w0 + int32(sRow[o1+2])*w1 + int32(sRow[o2+2])*w2 + int32(sRow[o3+2])*w3 + 128) >> 8
		a := (int32(sRow[o0+3])*w0 + int32(sRow[o1+3])*w1 + int32(sRow[o2+3])*w2 + int32(sRow[o3+3])*w3 + 128) >> 8
		hRow[xi] = [4]int16{int16(r), int16(g), int16(b), int16(a)}
	}
}

// simdWriteVertCubicI16RowGeneric 以纯Go执行双三次4-tap有符号定点垂直卷积、钳位预乘合法化并输出RGBA8行
// 入参: dRow 目标RGBA8行, tapRows 4行有符号int16采样行, tapW 4个14位定点垂直权重, outW 输出宽度, forceOpaque 是否强制不透明
func simdWriteVertCubicI16RowGeneric(dRow []byte, tapRows [4][][4]int16, tapW [4]int32, outW int, forceOpaque bool) {
	if outW <= 0 {
		return
	}
	_ = dRow[outW*4-1]
	r0, r1, r2, r3 := tapRows[0][:outW], tapRows[1][:outW], tapRows[2][:outW], tapRows[3][:outW]
	w0, w1, w2, w3 := tapW[0], tapW[1], tapW[2], tapW[3]
	for xi := range outW {
		p0, p1, p2, p3 := r0[xi], r1[xi], r2[xi], r3[xi]
		rv := (int32(p0[0])*w0 + int32(p1[0])*w1 + int32(p2[0])*w2 + int32(p3[0])*w3 + (1 << 19)) >> 20
		gv := (int32(p0[1])*w0 + int32(p1[1])*w1 + int32(p2[1])*w2 + int32(p3[1])*w3 + (1 << 19)) >> 20
		bv := (int32(p0[2])*w0 + int32(p1[2])*w1 + int32(p2[2])*w2 + int32(p3[2])*w3 + (1 << 19)) >> 20
		var av int32
		if forceOpaque {
			av = 255
		} else {
			av = (int32(p0[3])*w0 + int32(p1[3])*w1 + int32(p2[3])*w2 + int32(p3[3])*w3 + (1 << 19)) >> 20
			if av < 0 {
				av = 0
			} else if av > 255 {
				av = 255
			}
		}
		if rv < 0 {
			rv = 0
		} else if rv > av {
			rv = av
		}
		if gv < 0 {
			gv = 0
		} else if gv > av {
			gv = av
		}
		if bv < 0 {
			bv = 0
		} else if bv > av {
			bv = av
		}
		do := xi * 4
		dRow[do] = uint8(rv)
		dRow[do+1] = uint8(gv)
		dRow[do+2] = uint8(bv)
		dRow[do+3] = uint8(av)
	}
}

// simdWriteAlphaMaskFillGeneric 以纯Go向Alpha8掩码跨度填充固定覆盖率值
// 入参: dst 目标掩码跨度切片, cov 覆盖率
func simdWriteAlphaMaskFillGeneric(dst []byte, cov uint8) {
	for i := range dst {
		dst[i] = cov
	}
}

// simdWriteAlphaMaskMulGeneric 以纯Go将前序Alpha8掩码跨度按精确div255乘以cov写入目标跨度
// 入参: dst 目标掩码跨度, prev 前序掩码跨度, cov 覆盖率
func simdWriteAlphaMaskMulGeneric(dst, prev []byte, cov uint8) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = prev[n-1]
	c32 := uint32(cov)
	for i := range dst {
		p := c32*uint32(prev[i]) + 128
		dst[i] = uint8((p + (p >> 8)) >> 8)
	}
}

// simdFillRadialGradSpanOpaqueGeneric 以纯Go双精度平方根查表填充同心圆径向渐变Span
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, rx/ry 初始相对中心坐标, m0/m3 X步进增量, scale LUT缩放系数, r1Sq 半径平方, count 像素数
func simdFillRadialGradSpanOpaqueGeneric(dst []byte, lut *[1024]uint32, rx, ry, m0, m3, scale, r1Sq float64, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	off := 0
	for range count {
		d2 := rx*rx + ry*ry
		rx += m0
		ry += m3
		idx := 1023
		if d2 < r1Sq {
			v := math.Sqrt(d2)*scale + 0.5
			if v < 1023.0 {
				idx = int(v)
			}
		}
		binary.LittleEndian.PutUint32(dst[off:], lut[idx])
		off += 4
	}
}

// simdJPEGMCU420YCCKToCMYKGeneric 以纯Go将16x16的4:2:0:4 YCCK MCU精确转换为标准CMYK像素块
// 入参: dst 目标MCU左上角起始切片, stride 行跨度, yBlk 四个8x8亮度块, cbBlk/crBlk 8x8色度块, kBlk 四个8x8黑版块
func simdJPEGMCU420YCCKToCMYKGeneric(dst []byte, stride int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8, kBlk *[4][64]uint8) {
	_ = dst[15*stride+63]
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	for cy := range 8 {
		ySub := (cy >> 2) * 2
		yRowInBlk := (cy & 3) * 16
		yl0 := yBlk[ySub][yRowInBlk : yRowInBlk+8]
		yl1 := yBlk[ySub][yRowInBlk+8 : yRowInBlk+16]
		yr0 := yBlk[ySub+1][yRowInBlk : yRowInBlk+8]
		yr1 := yBlk[ySub+1][yRowInBlk+8 : yRowInBlk+16]
		kl0 := kBlk[ySub][yRowInBlk : yRowInBlk+8]
		kl1 := kBlk[ySub][yRowInBlk+8 : yRowInBlk+16]
		kr0 := kBlk[ySub+1][yRowInBlk : yRowInBlk+8]
		kr1 := kBlk[ySub+1][yRowInBlk+8 : yRowInBlk+16]
		cbRow := cbBlk[cy*8 : cy*8+8]
		crRow := crBlk[cy*8 : cy*8+8]
		d0 := dst[(cy*2)*stride : (cy*2)*stride+64]
		d1 := dst[(cy*2+1)*stride : (cy*2+1)*stride+64]
		for cx := range 4 {
			cb, cr := cbRow[cx], crRow[cx]
			crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
			lx := cx * 2
			do := cx * 8
			p00 := (ycbcrPixelPack(yl0[lx], crR, cbcrG, cbB) & 0x00FFFFFF) | uint32(255-kl0[lx])<<24
			p01 := (ycbcrPixelPack(yl0[lx+1], crR, cbcrG, cbB) & 0x00FFFFFF) | uint32(255-kl0[lx+1])<<24
			p10 := (ycbcrPixelPack(yl1[lx], crR, cbcrG, cbB) & 0x00FFFFFF) | uint32(255-kl1[lx])<<24
			p11 := (ycbcrPixelPack(yl1[lx+1], crR, cbcrG, cbB) & 0x00FFFFFF) | uint32(255-kl1[lx+1])<<24
			binary.LittleEndian.PutUint64(d0[do:], uint64(p00)|uint64(p01)<<32)
			binary.LittleEndian.PutUint64(d1[do:], uint64(p10)|uint64(p11)<<32)
		}
		for cx := range 4 {
			cb, cr := cbRow[cx+4], crRow[cx+4]
			crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
			lx := cx * 2
			do := 32 + cx*8
			p00 := (ycbcrPixelPack(yr0[lx], crR, cbcrG, cbB) & 0x00FFFFFF) | uint32(255-kr0[lx])<<24
			p01 := (ycbcrPixelPack(yr0[lx+1], crR, cbcrG, cbB) & 0x00FFFFFF) | uint32(255-kr0[lx+1])<<24
			p10 := (ycbcrPixelPack(yr1[lx], crR, cbcrG, cbB) & 0x00FFFFFF) | uint32(255-kr1[lx])<<24
			p11 := (ycbcrPixelPack(yr1[lx+1], crR, cbcrG, cbB) & 0x00FFFFFF) | uint32(255-kr1[lx+1])<<24
			binary.LittleEndian.PutUint64(d0[do:], uint64(p00)|uint64(p01)<<32)
			binary.LittleEndian.PutUint64(d1[do:], uint64(p10)|uint64(p11)<<32)
		}
	}
}

// simdUnpackRGB24ToRGBA8Generic 以纯Go 4像素展开将RGB24扫描线转为不透明RGBA8行
// 入参: dst 目标RGBA8切片, src 源RGB24切片, count 像素数
func simdUnpackRGB24ToRGBA8Generic(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	_ = src[count*3-1]
	si, di := 0, 0
	n := count * 3
	for ; si+12 <= n; si += 12 {
		dst[di], dst[di+1], dst[di+2], dst[di+3] = src[si], src[si+1], src[si+2], 255
		dst[di+4], dst[di+5], dst[di+6], dst[di+7] = src[si+3], src[si+4], src[si+5], 255
		dst[di+8], dst[di+9], dst[di+10], dst[di+11] = src[si+6], src[si+7], src[si+8], 255
		dst[di+12], dst[di+13], dst[di+14], dst[di+15] = src[si+9], src[si+10], src[si+11], 255
		di += 16
	}
	for ; si < n; si += 3 {
		dst[di], dst[di+1], dst[di+2], dst[di+3] = src[si], src[si+1], src[si+2], 255
		di += 4
	}
}

// simdPremulNRGBA8RowGeneric 以纯Go精确div255将非预乘NRGBA8行预乘写入dst并返回是否全不透明
// 入参: dst 目标预乘RGBA8行, src 源非预乘NRGBA8行, count 像素数
// 返回: bool 本行是否全不透明
func simdPremulNRGBA8RowGeneric(dst, src []byte, count int) bool {
	if count <= 0 {
		return true
	}
	n := count * 4
	_ = dst[n-1]
	_ = src[n-1]
	allOpaque := true
	for i := 0; i < n; i += 4 {
		a := src[i+3]
		if a == 255 {
			dst[i], dst[i+1], dst[i+2], dst[i+3] = src[i], src[i+1], src[i+2], 255
			continue
		}
		allOpaque = false
		if a == 0 {
			dst[i], dst[i+1], dst[i+2], dst[i+3] = 0, 0, 0, 0
			continue
		}
		a32 := uint32(a)
		dst[i] = uint8(div255(uint32(src[i]) * a32))
		dst[i+1] = uint8(div255(uint32(src[i+1]) * a32))
		dst[i+2] = uint8(div255(uint32(src[i+2]) * a32))
		dst[i+3] = a
	}
	return allOpaque
}

// simdBoxBlurVStepGeneric 以纯Go执行单行垂直盒式模糊32-bit定点均值写出并融合更新行累加器
// 入参: dst 输出行, addRow 入窗行, subRow 出窗行, acc 32-bit累加器, half 舍入偏置, mul32 32-bit定点倒数乘子
func simdBoxBlurVStepGeneric(dst, addRow, subRow []byte, acc []uint32, half, mul32 uint32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = addRow[n-1]
	_ = subRow[n-1]
	_ = acc[n-1]
	m64 := uint64(mul32)
	for i := range n {
		a := acc[i]
		dst[i] = uint8((uint64(a+half) * m64) >> 32)
		acc[i] = a + uint32(addRow[i]) - uint32(subRow[i])
	}
}

// simdBoxBlurVWriteGeneric 以纯Go执行单行垂直盒式模糊32-bit定点均值写出输出
// 入参: dst 输出行, acc 32-bit累加器, half 舍入偏置, mul32 32-bit定点倒数乘子
func simdBoxBlurVWriteGeneric(dst []byte, acc []uint32, half, mul32 uint32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = acc[n-1]
	m64 := uint64(mul32)
	for i := range n {
		dst[i] = uint8((uint64(acc[i]+half) * m64) >> 32)
	}
}

// simdBoxBlurVAccAddGeneric 以纯Go将字节行累加至32-bit垂直盒滤累加器
// 入参: acc 累加器切片, row 待累加字节行
func simdBoxBlurVAccAddGeneric(acc []uint32, row []byte) {
	n := len(row)
	if n == 0 {
		return
	}
	_ = acc[n-1]
	for i := range n {
		acc[i] += uint32(row[i])
	}
}

// simdBoxBlurVAccSubGeneric 以纯Go从32-bit垂直盒滤累加器减去字节行
// 入参: acc 累加器切片, row 待减字节行
func simdBoxBlurVAccSubGeneric(acc []uint32, row []byte) {
	n := len(row)
	if n == 0 {
		return
	}
	_ = acc[n-1]
	for i := range n {
		acc[i] -= uint32(row[i])
	}
}

// simdBoxBlurHRGBASpanGeneric 以纯Go执行RGBA8单行水平盒式模糊左/中/右段滑动更新与写出
// 入参: dst 输出像素切片, addSrc 入窗源切片, subSrc 出窗源切片, acc 四通道累加器, count 像素数, addStep 入窗字节步长(0或4), subStep 出窗字节步长(0或4), half 舍入偏置, mul32 32-bit定点倒数乘子
func simdBoxBlurHRGBASpanGeneric(dst, addSrc, subSrc []byte, acc *[4]uint32, count, addStep, subStep int, half, mul32 uint32) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	sr, sg, sb, sa := acc[0], acc[1], acc[2], acc[3]
	m64 := uint64(mul32)
	ao, so, do := 0, 0, 0
	for range count {
		px := uint32((uint64(sr+half)*m64)>>32) | uint32((uint64(sg+half)*m64)>>32)<<8 | uint32((uint64(sb+half)*m64)>>32)<<16 | uint32((uint64(sa+half)*m64)>>32)<<24
		binary.LittleEndian.PutUint32(dst[do:], px)
		sr += uint32(addSrc[ao]) - uint32(subSrc[so])
		sg += uint32(addSrc[ao+1]) - uint32(subSrc[so+1])
		sb += uint32(addSrc[ao+2]) - uint32(subSrc[so+2])
		sa += uint32(addSrc[ao+3]) - uint32(subSrc[so+3])
		do += 4
		ao += addStep
		so += subStep
	}
	acc[0], acc[1], acc[2], acc[3] = sr, sg, sb, sa
}

// simdBoxBlurHAlpha4RowsGeneric 以纯Go执行4行并行Alpha8水平盒式模糊段滑动更新与写出
// 入参: d0..d3 输出4行, a0..a3 入窗4行, s0..s3 出窗4行, sums 4行累加器, count 像素数, addMode/subMode 是否加减(0或1), half 舍入偏置, mul32 32-bit定点倒数乘子
func simdBoxBlurHAlpha4RowsGeneric(d0, d1, d2, d3, a0, a1, a2, a3, s0, s1, s2, s3 []byte, sums *[4]uint32, count, addMode, subMode int, half, mul32 uint32) {
	if count <= 0 {
		return
	}
	v0, v1, v2, v3 := sums[0], sums[1], sums[2], sums[3]
	m64 := uint64(mul32)
	if addMode != 0 && subMode != 0 {
		for x := range count {
			d0[x] = uint8((uint64(v0+half) * m64) >> 32)
			d1[x] = uint8((uint64(v1+half) * m64) >> 32)
			d2[x] = uint8((uint64(v2+half) * m64) >> 32)
			d3[x] = uint8((uint64(v3+half) * m64) >> 32)
			v0 += uint32(a0[x]) - uint32(s0[x])
			v1 += uint32(a1[x]) - uint32(s1[x])
			v2 += uint32(a2[x]) - uint32(s2[x])
			v3 += uint32(a3[x]) - uint32(s3[x])
		}
	} else if addMode != 0 {
		for x := range count {
			d0[x] = uint8((uint64(v0+half) * m64) >> 32)
			d1[x] = uint8((uint64(v1+half) * m64) >> 32)
			d2[x] = uint8((uint64(v2+half) * m64) >> 32)
			d3[x] = uint8((uint64(v3+half) * m64) >> 32)
			v0 += uint32(a0[x])
			v1 += uint32(a1[x])
			v2 += uint32(a2[x])
			v3 += uint32(a3[x])
		}
	} else {
		for x := range count {
			d0[x] = uint8((uint64(v0+half) * m64) >> 32)
			d1[x] = uint8((uint64(v1+half) * m64) >> 32)
			d2[x] = uint8((uint64(v2+half) * m64) >> 32)
			d3[x] = uint8((uint64(v3+half) * m64) >> 32)
			v0 -= uint32(s0[x])
			v1 -= uint32(s1[x])
			v2 -= uint32(s2[x])
			v3 -= uint32(s3[x])
		}
	}
	sums[0], sums[1], sums[2], sums[3] = v0, v1, v2, v3
}

// simdExtractAlphaRGBA8Generic 以纯Go 4像素展开从RGBA8行提取单通道Alpha8字节行
// 入参: dst 目标Alpha8行, src 源RGBA8行, count 像素数
func simdExtractAlphaRGBA8Generic(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count-1]
	_ = src[count*4-1]
	x := 0
	for ; x+4 <= count; x += 4 {
		o := x * 4
		dst[x] = src[o+3]
		dst[x+1] = src[o+7]
		dst[x+2] = src[o+11]
		dst[x+3] = src[o+15]
	}
	for ; x < count; x++ {
		dst[x] = src[x*4+3]
	}
}

// simdExtractBilinearAlphaRGBA8Generic 以纯Go执行双行亚像素双线性Alpha提取
// 入参: dst 目标Alpha8行, r0 上源RGBA8行, r1 下源RGBA8行, count 像素数, w00/w10/w01/w11 16-bit双线性权重
func simdExtractBilinearAlphaRGBA8Generic(dst, r0, r1 []byte, count int, w00, w10, w01, w11 uint32) {
	if count <= 0 {
		return
	}
	_ = dst[count-1]
	_ = r0[(count+1)*4-1]
	_ = r1[(count+1)*4-1]
	for x := range count {
		o := x * 4
		dst[x] = uint8((uint32(r0[o+3])*w00 + uint32(r0[o+7])*w10 + uint32(r1[o+3])*w01 + uint32(r1[o+7])*w11 + 32768) >> 16)
	}
}

// simdComposeShadowOverRGBA8Generic 以纯Go将阴影LUT查表结果与源RGBA8行按SrcOver精确合成
// 入参: dst 目标RGBA8行, src 源RGBA8行, mask 模糊Alpha8行, lut 256级打包预乘查找表, count 像素数
func simdComposeShadowOverRGBA8Generic(dst, src, mask []byte, lut *[256]uint32, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	_ = mask[count-1]
	for x := range count {
		o := x * 4
		sPx := binary.LittleEndian.Uint32(src[o:])
		sa := sPx >> 24
		if sa == 255 {
			binary.LittleEndian.PutUint32(dst[o:], sPx)
			continue
		}
		shPx := lut[mask[x]]
		if sa == 0 {
			binary.LittleEndian.PutUint32(dst[o:], shPx)
			continue
		}
		if shPx>>24 == 0 {
			binary.LittleEndian.PutUint32(dst[o:], sPx)
			continue
		}
		inv := 255 - sa
		sr, sg, sb := sPx&0xFF, (sPx>>8)&0xFF, (sPx>>16)&0xFF
		hr, hg, hb, ha := shPx&0xFF, (shPx>>8)&0xFF, (shPx>>16)&0xFF, shPx>>24
		outR := min(255, sr+div255(hr*inv))
		outG := min(255, sg+div255(hg*inv))
		outB := min(255, sb+div255(hb*inv))
		outA := min(255, sa+div255(ha*inv))
		binary.LittleEndian.PutUint32(dst[o:], outR|outG<<8|outB<<16|outA<<24)
	}
}

// simdComposeInnerShadowRGBA8Generic 以纯Go将反相模糊后的内阴影LUT与源RGBA8行按SrcAtop精确合成
// 入参: dst 目标RGBA8行, src 源RGBA8行, blurAlpha 模糊后源Alpha8行, lut 256级打包预乘查找表, count 像素数
func simdComposeInnerShadowRGBA8Generic(dst, src, blurAlpha []byte, lut *[256]uint32, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	_ = blurAlpha[count-1]
	for x := range count {
		o := x * 4
		sPx := binary.LittleEndian.Uint32(src[o:])
		sa := sPx >> 24
		if sa == 0 {
			binary.LittleEndian.PutUint32(dst[o:], 0)
			continue
		}
		shMask := 255 - blurAlpha[x]
		if shMask == 0 {
			binary.LittleEndian.PutUint32(dst[o:], sPx)
			continue
		}
		shPx := lut[shMask]
		ha := shPx >> 24
		if ha == 0 {
			binary.LittleEndian.PutUint32(dst[o:], sPx)
			continue
		}
		invH := 255 - ha
		sr, sg, sb := sPx&0xFF, (sPx>>8)&0xFF, (sPx>>16)&0xFF
		hr, hg, hb := shPx&0xFF, (shPx>>8)&0xFF, (shPx>>16)&0xFF
		outR := min(sa, div255(hr*sa+sr*invH))
		outG := min(sa, div255(hg*sa+sg*invH))
		outB := min(sa, div255(hb*sa+sb*invH))
		binary.LittleEndian.PutUint32(dst[o:], outR|outG<<8|outB<<16|sa<<24)
	}
}

// simdColorMatrixRGBA8RowGeneric 以纯Go双精度对整行预乘RGBA8像素应用5x4色彩矩阵并写出目标行
// 入参: dst 目标RGBA8行, src 源RGBA8行, count 像素数, km 预打包列向量矩阵, invAlpha 256级Alpha倒数表
func simdColorMatrixRGBA8RowGeneric(dst, src []byte, count int, km *colorMatrixKernel, invAlpha *[256]float64) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	const inv255 = 1.0 / 255.0
	zeroPx := km.zeroPx
	for x := range count {
		o := x * 4
		sa := src[o+3]
		if sa == 0 {
			binary.LittleEndian.PutUint32(dst[o:], zeroPx)
			continue
		}
		var nr, ng, nb, na float64
		if sa == 255 {
			sr, sg, sb := float64(src[o]), float64(src[o+1]), float64(src[o+2])
			nr = float64(float64(km.col0s[0]*sr)+float64(km.col1s[0]*sg)) + float64(float64(km.col2s[0]*sb)+km.off1[0])
			ng = float64(float64(km.col0s[1]*sr)+float64(km.col1s[1]*sg)) + float64(float64(km.col2s[1]*sb)+km.off1[1])
			nb = float64(float64(km.col0s[2]*sr)+float64(km.col1s[2]*sg)) + float64(float64(km.col2s[2]*sb)+km.off1[2])
			na = float64(float64(km.col0s[3]*sr)+float64(km.col1s[3]*sg)) + float64(float64(km.col2s[3]*sb)+km.off1[3])
		} else {
			invA := invAlpha[sa]
			sr := min(float64(src[o])*invA, 1)
			sg := min(float64(src[o+1])*invA, 1)
			sb := min(float64(src[o+2])*invA, 1)
			a := float64(sa) * inv255
			nr = float64(float64(km.col0[0]*sr)+float64(km.col1[0]*sg)) + float64(float64(km.col2[0]*sb)+float64(km.col3[0]*a)) + km.col4[0]
			ng = float64(float64(km.col0[1]*sr)+float64(km.col1[1]*sg)) + float64(float64(km.col2[1]*sb)+float64(km.col3[1]*a)) + km.col4[1]
			nb = float64(float64(km.col0[2]*sr)+float64(km.col1[2]*sg)) + float64(float64(km.col2[2]*sb)+float64(km.col3[2]*a)) + km.col4[2]
			na = float64(float64(km.col0[3]*sr)+float64(km.col1[3]*sg)) + float64(float64(km.col2[3]*sb)+float64(km.col3[3]*a)) + km.col4[3]
		}
		if !(na > 0) {
			binary.LittleEndian.PutUint32(dst[o:], 0)
			continue
		}
		if na > 1 {
			na = 1
		}
		nr = clampUnit64(nr) * na
		ng = clampUnit64(ng) * na
		nb = clampUnit64(nb) * na
		outR := uint32(uint8(float64(nr*255.0) + 0.5))
		outG := uint32(uint8(float64(ng*255.0) + 0.5))
		outB := uint32(uint8(float64(nb*255.0) + 0.5))
		outA := uint32(uint8(float64(na*255.0) + 0.5))
		binary.LittleEndian.PutUint32(dst[o:], outR|outG<<8|outB<<16|outA<<24)
	}
}

// simdWriteVertFixedGray8RowGeneric 以纯Go执行Gray8定点垂直卷积并输出单字节灰度行
// 入参: dRow 目标Gray8行, tapRows 水平重采样后的16位定点行列表, tapW 14位定点垂直权重, nTaps 垂直tap数, outW 输出宽度
func simdWriteVertFixedGray8RowGeneric(dRow []byte, tapRows [][][4]uint16, tapW []uint32, nTaps, outW int) {
	if outW <= 0 || nTaps <= 0 {
		return
	}
	_ = dRow[outW-1]
	if nTaps == 1 {
		r0 := tapRows[0][:outW]
		w0 := tapW[0]
		for xi := range outW {
			dRow[xi] = uint8((uint32(r0[xi][0])*w0 + fixedVertHalf) >> fixedVertShift)
		}
		return
	}
	if nTaps == 2 {
		r0 := tapRows[0][:outW]
		r1 := tapRows[1][:outW]
		w0, w1 := tapW[0], tapW[1]
		for xi := range outW {
			dRow[xi] = uint8((uint32(r0[xi][0])*w0 + uint32(r1[xi][0])*w1 + fixedVertHalf) >> fixedVertShift)
		}
		return
	}
	for xi := range outW {
		acc := uint32(fixedVertHalf)
		for k := range nTaps {
			acc += uint32(tapRows[k][xi][0]) * tapW[k]
		}
		dRow[xi] = uint8(acc >> fixedVertShift)
	}
}

// simdSampleAffineBilinearRGBA8Generic 以纯Go 16.16定点DDA执行旋转/斜切内区双线性RGBA8采样
// 入参: dst 目标RGBA8起始切片, src 源像素字节切片, srcStride 源行跨度, uFix/vFix 初始16.16坐标, duFix/dvFix X步进增量, count 像素数, forceOpaque 是否强制不透明
func simdSampleAffineBilinearRGBA8Generic(dst, src []byte, srcStride int, uFix, vFix, duFix, dvFix int64, count int, forceOpaque bool) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	do := 0
	for range count {
		ix0 := int(uFix >> 16)
		iy0 := int(vFix >> 16)
		tx := uint32((uFix >> 5) & 2047)
		ty := uint32((vFix >> 5) & 2047)
		uFix += duFix
		vFix += dvFix
		ux := 2048 - tx
		uy := 2048 - ty
		w00, w10, w01, w11 := ux*uy, tx*uy, ux*ty, tx*ty
		r0 := src[iy0*srcStride+ix0*4:]
		r1 := src[(iy0+1)*srcStride+ix0*4:]
		r8 := (uint32(r0[0])*w00 + uint32(r0[4])*w10 + uint32(r1[0])*w01 + uint32(r1[4])*w11 + (1 << 21)) >> 22
		g8 := (uint32(r0[1])*w00 + uint32(r0[5])*w10 + uint32(r1[1])*w01 + uint32(r1[5])*w11 + (1 << 21)) >> 22
		b8 := (uint32(r0[2])*w00 + uint32(r0[6])*w10 + uint32(r1[2])*w01 + uint32(r1[6])*w11 + (1 << 21)) >> 22
		a8 := uint32(255)
		if !forceOpaque {
			a8 = (uint32(r0[3])*w00 + uint32(r0[7])*w10 + uint32(r1[3])*w01 + uint32(r1[7])*w11 + (1 << 21)) >> 22
		}
		binary.LittleEndian.PutUint32(dst[do:], r8|g8<<8|b8<<16|a8<<24)
		do += 4
	}
}

// simdFillTwoCircleRadialGradSpanGeneric 以纯Go求解非同心双圆径向渐变SpreadPad扫描行并查表写出RGBA8像素
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, p 双圆渐变预计算参数, lx/ly 初始局部坐标, count 像素数
func simdFillTwoCircleRadialGradSpanGeneric(dst []byte, lut *[1024]uint32, p *twoCircleRadialSpanParams, lx, ly float64, count int) {
	if count <= 0 {
		return
	}
	_ = dst[count*4-1]
	px, py := lx-p.c0x, ly-p.c0y
	dx, dy, r0, dr, r0Sq, a := p.dx, p.dy, p.r0, p.dr, p.r0Sq, p.a
	r0dr := r0 * dr
	fourA := 4 * a
	twoA := 2 * a
	m0, m3 := p.m0, p.m3
	extStart := p.extStart != 0
	extEnd := p.extEnd != 0
	var missPx uint32
	if p.hasBg != 0 {
		missPx = p.bgPx
	}
	off := 0
	for range count {
		b := -2 * (px*dx + py*dy + r0dr)
		c := px*px + py*py - r0Sq
		px += m0
		py += m3
		disc := b*b - fourA*c
		if disc < 0 {
			binary.LittleEndian.PutUint32(dst[off:], missPx)
			off += 4
			continue
		}
		q := -0.5 * (b + math.Copysign(math.Sqrt(disc), b))
		t0, t1 := math.NaN(), math.NaN()
		if q == 0 {
			t0 = -b / twoA
		} else {
			t0, t1 = q/a, c/q
		}
		best := math.Inf(-1)
		if t0-t0 == 0 && r0+t0*dr >= -1e-9 && (t0 >= 0 || extStart) && (t0 <= 1 || extEnd) {
			best = t0
		}
		if t1-t1 == 0 && r0+t1*dr >= -1e-9 && (t1 >= 0 || extStart) && (t1 <= 1 || extEnd) && t1 > best {
			best = t1
		}
		if best > math.Inf(-1) {
			idx := 0
			if best >= 1 {
				idx = 1023
			} else if best > 0 {
				idx = min(int(best*1023.0+0.5), 1023)
			}
			binary.LittleEndian.PutUint32(dst[off:], lut[idx])
		} else {
			binary.LittleEndian.PutUint32(dst[off:], missPx)
		}
		off += 4
	}
}

// simdCMYKToRGBA8RowGeneric 以纯Go无除法精确整数算术将count个CMYK像素行转换为不透明RGBA8行（与color.CMYKToRGB逐像素恒等）
// 入参: dst 目标RGBA8行切片, src 源CMYK行切片, count 像素数
func simdCMYKToRGBA8RowGeneric(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	n := count * 4
	_ = dst[n-1]
	_ = src[n-1]
	for i := 0; i < n; i += 4 {
		wk := uint32(255 - src[i+3])
		pr := uint32(255-src[i]) * wk
		ur := pr + (pr >> 8)
		pg := uint32(255-src[i+1]) * wk
		ug := pg + (pg >> 8)
		pb := uint32(255-src[i+2]) * wk
		ub := pb + (pb >> 8)
		dst[i] = uint8(((ur + 1) + ((ur + 1) >> 8)) >> 8)
		dst[i+1] = uint8(((ug + 1) + ((ug + 1) >> 8)) >> 8)
		dst[i+2] = uint8(((ub + 1) + ((ub + 1) >> 8)) >> 8)
		dst[i+3] = 255
	}
}

// simdMipmapOddXRGBA8Generic 以纯Go定点倒数乘子（den<=4096无除法，超出精确回退）执行奇数宽RGBA8水平降采
// 入参: dst 目标RGBA8行, src 源RGBA8行, srcW 源宽(2*dstW+1), dstW 目标宽
func simdMipmapOddXRGBA8Generic(dst, src []byte, srcW, dstW int) {
	if dstW <= 0 {
		return
	}
	den := uint32(srcW)
	half := den >> 1
	w1 := uint32(dstW)
	_ = dst[dstW*4-1]
	_ = src[srcW*4-1]
	if den <= 4096 {
		mul := ((uint64(1) << 32) + uint64(den) - 1) / uint64(den)
		for j := range dstW {
			w0 := uint32(dstW - j)
			w2 := uint32(j + 1)
			so := j * 8
			do := j * 4
			n0 := uint64(uint32(src[so])*w0 + uint32(src[so+4])*w1 + uint32(src[so+8])*w2 + half)
			n1 := uint64(uint32(src[so+1])*w0 + uint32(src[so+5])*w1 + uint32(src[so+9])*w2 + half)
			n2 := uint64(uint32(src[so+2])*w0 + uint32(src[so+6])*w1 + uint32(src[so+10])*w2 + half)
			n3 := uint64(uint32(src[so+3])*w0 + uint32(src[so+7])*w1 + uint32(src[so+11])*w2 + half)
			dst[do] = uint8((n0 * mul) >> 32)
			dst[do+1] = uint8((n1 * mul) >> 32)
			dst[do+2] = uint8((n2 * mul) >> 32)
			dst[do+3] = uint8((n3 * mul) >> 32)
		}
		return
	}
	for j := range dstW {
		w0 := uint32(dstW - j)
		w2 := uint32(j + 1)
		so := j * 8
		do := j * 4
		dst[do] = uint8((uint32(src[so])*w0 + uint32(src[so+4])*w1 + uint32(src[so+8])*w2 + half) / den)
		dst[do+1] = uint8((uint32(src[so+1])*w0 + uint32(src[so+5])*w1 + uint32(src[so+9])*w2 + half) / den)
		dst[do+2] = uint8((uint32(src[so+2])*w0 + uint32(src[so+6])*w1 + uint32(src[so+10])*w2 + half) / den)
		dst[do+3] = uint8((uint32(src[so+3])*w0 + uint32(src[so+7])*w1 + uint32(src[so+11])*w2 + half) / den)
	}
}

// simdMipmapOddYRGBA8Generic 以纯Go定点倒数乘子（den<=4096无除法，超出精确回退）执行奇数高三行RGBA8垂直降采
// 入参: dst 目标行, r0/r1/r2 连续三行源数据, dstW 像素宽, w0/w1/w2 权重, den 总权重分母
func simdMipmapOddYRGBA8Generic(dst, r0, r1, r2 []byte, dstW int, w0, w1, w2, den uint32) {
	if dstW <= 0 {
		return
	}
	n := dstW * 4
	half := den >> 1
	_ = dst[n-1]
	_ = r0[n-1]
	_ = r1[n-1]
	_ = r2[n-1]
	if den <= 4096 {
		mul := ((uint64(1) << 32) + uint64(den) - 1) / uint64(den)
		for i := range n {
			num := uint64(uint32(r0[i])*w0 + uint32(r1[i])*w1 + uint32(r2[i])*w2 + half)
			dst[i] = uint8((num * mul) >> 32)
		}
		return
	}
	for i := range n {
		dst[i] = uint8((uint32(r0[i])*w0 + uint32(r1[i])*w1 + uint32(r2[i])*w2 + half) / den)
	}
}
