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

//go:build amd64

package gfxgo

// init 在amd64平台通过零依赖CPUID与XGETBV探测OS与CPU对AVX2的支持状态
func init() {
	simdHasAVX2 = cpuHasAVX2Asm()
}

// cpuHasAVX2Asm 通过CPUID与XGETBV探测当前CPU与操作系统是否支持AVX2指令集
//
//go:noescape
func cpuHasAVX2Asm() bool

// adler32AVX2 使用AVX2内核按32字节步进增量更新Adler-32校验和
//
//go:noescape
func adler32AVX2(s1, s2 uint32, p *byte, n int) uint32

// packRGBAtoRGB24AVX2 使用AVX2内核将RGBA像素批量紧凑打包为RGB24序列
//
//go:noescape
func packRGBAtoRGB24AVX2(dst, src *byte, count int)

// pngRowNoneSADAVX2 使用AVX2内核按64字节步进计算None滤波行带提前剪枝SAD
//
//go:noescape
func pngRowNoneSADAVX2(cur *byte, n int, limit uint32) uint32

// pngFilterSubUpSADAVX2 使用AVX2内核按64字节步进计算Sub或Up滤波并累计带剪枝SAD
//
//go:noescape
func pngFilterSubUpSADAVX2(dst, cur, ref *byte, n int, limit uint32) uint32

// pngFilterAvgSADAVX2 使用AVX2内核按64字节步进计算Average滤波并累计带剪枝SAD
//
//go:noescape
func pngFilterAvgSADAVX2(dst, cur, left, up *byte, n int, limit uint32) uint32

// pngFilterPaethSADAVX2 使用AVX2内核按64字节步进计算Paeth滤波并累计带剪枝SAD
//
//go:noescape
func pngFilterPaethSADAVX2(dst, cur, left, up, upLeft *byte, n int, limit uint32) uint32

// fillSolid32AVX2 使用AVX2内核批量填充32位纯色像素
//
//go:noescape
func fillSolid32AVX2(dst *byte, px uint32, count int)

// blendSolidSpanAVX2 使用AVX2内核执行预乘纯色SrcOver行合成
//
//go:noescape
func blendSolidSpanAVX2(dst *byte, srcRGBA uint32, inv uint32, count int)

// blitGlyphSolidAVX2 使用AVX2内核执行不透明纯色字形Alpha8覆盖率行合成
//
//go:noescape
func blitGlyphSolidAVX2(dst, alpha *byte, srcRGBA uint32, count int, dstOpaque uint32)

// blendPremulRowAVX2 使用AVX2内核执行预乘RGBA8源行SrcOver合成
//
//go:noescape
func blendPremulRowAVX2(dst, src *byte, count int, opByte uint32)

// resampleHorizBilinearU16AVX2 使用AVX2内核执行2-tap双线性14位定点水平卷积
//
//go:noescape
func resampleHorizBilinearU16AVX2(sRow *byte, taps *axisTap, hRow *[4]uint16, outN int)

// writeVertFixedRowAVX2 使用AVX2内核执行14位定点垂直卷积并输出RGBA8行
//
//go:noescape
func writeVertFixedRowAVX2(dRow *byte, rowPtrs **uint16, tapW *uint32, nTaps, outW int, forceOpaque uint32)

// extractRGBAMCU420OpaqueAVX2 使用AVX2内核提取16x16不透明RGBA宏块为JPEG 4:2:0亮度与色度块
//
//go:noescape
func extractRGBAMCU420OpaqueAVX2(pix *byte, stride int, yBlocks *[4][64]int32, cb, cr *[64]int32)

// jpegFDCTLLMAVX2 使用AVX2内核执行8x8整数LLM正向离散余弦变换
//
//go:noescape
func jpegFDCTLLMAVX2(b *[64]int32)

// rgbaAllOpaqueAVX2 使用AVX2内核检查RGBA像素行Alpha通道是否全为255
//
//go:noescape
func rgbaAllOpaqueAVX2(pix *byte, n int) bool

// simdAdler32Update 优先通过AVX2内核增量更新Adler-32校验和并自动处理不足32字节尾段
// 入参: adler 当前校验和, p 待累加字节切片
// 返回: uint32 更新后校验和
func simdAdler32Update(adler uint32, p []byte) uint32 {
	n := len(p)
	if !simdHasAVX2 || n < 32 {
		return simdAdler32UpdateGeneric(adler, p)
	}
	vecN := n &^ 31
	adler = adler32AVX2(adler&0xffff, adler>>16, &p[0], vecN)
	if vecN < n {
		return simdAdler32UpdateGeneric(adler, p[vecN:])
	}
	return adler
}

// simdPackRGBAtoRGB24 优先通过AVX2内核打包RGBA像素为紧凑RGB24序列
// 入参: dst 输出RGB24切片, src 源RGBA切片, count 像素数
func simdPackRGBAtoRGB24(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdPackRGBAtoRGB24Generic(dst, src, count)
		return
	}
	_ = dst[count*3-1]
	_ = src[count*4-1]
	vec := count &^ 7
	packRGBAtoRGB24AVX2(&dst[0], &src[0], vec)
	if vec < count {
		simdPackRGBAtoRGB24Generic(dst[vec*3:], src[vec*4:], count-vec)
	}
}

// simdPNGRowNoneSAD 优先通过AVX2内核计算None滤波行带提前剪枝SAD
// 入参: cur 当前行字节切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGRowNoneSAD(cur []byte, limit uint32) uint32 {
	n := len(cur)
	if n == 0 {
		return 0
	}
	if !simdHasAVX2 || n < 32 {
		return simdPNGRowNoneSADGeneric(cur, limit)
	}
	vecN := n &^ 31
	sad := pngRowNoneSADAVX2(&cur[0], vecN, limit)
	if sad >= limit || vecN == n {
		return sad
	}
	return sad + simdPNGRowNoneSADGeneric(cur[vecN:], limit-sad)
}

// simdPNGFilterSubUpSAD 优先通过AVX2内核计算Sub/Up滤波与带提前剪枝的SAD
// 入参: dst 输出差分切片, cur 当前切片, ref 参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGFilterSubUpSAD(dst, cur, ref []byte, limit uint32) uint32 {
	n := len(cur)
	if n == 0 {
		return 0
	}
	if !simdHasAVX2 || n < 32 {
		return simdPNGFilterSubUpSADGeneric(dst, cur, ref, limit)
	}
	_ = dst[n-1]
	_ = ref[n-1]
	vecN := n &^ 31
	sad := pngFilterSubUpSADAVX2(&dst[0], &cur[0], &ref[0], vecN, limit)
	if sad >= limit || vecN == n {
		return sad
	}
	return sad + simdPNGFilterSubUpSADGeneric(dst[vecN:], cur[vecN:], ref[vecN:], limit-sad)
}

// simdPNGFilterAvgSAD 优先通过AVX2内核计算Average滤波与带提前剪枝的SAD
// 入参: dst 输出差分切片, cur 当前切片, left 左参考切片, up 上参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGFilterAvgSAD(dst, cur, left, up []byte, limit uint32) uint32 {
	n := len(cur)
	if n == 0 {
		return 0
	}
	if !simdHasAVX2 || n < 32 {
		return simdPNGFilterAvgSADGeneric(dst, cur, left, up, limit)
	}
	_ = dst[n-1]
	_ = left[n-1]
	_ = up[n-1]
	vecN := n &^ 31
	sad := pngFilterAvgSADAVX2(&dst[0], &cur[0], &left[0], &up[0], vecN, limit)
	if sad >= limit || vecN == n {
		return sad
	}
	return sad + simdPNGFilterAvgSADGeneric(dst[vecN:], cur[vecN:], left[vecN:], up[vecN:], limit-sad)
}

// simdPNGFilterPaethSAD 优先通过AVX2内核计算Paeth滤波与带提前剪枝的SAD
// 入参: dst 输出差分切片, cur 当前切片, left 左参考切片, up 上参考切片, upLeft 左上参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGFilterPaethSAD(dst, cur, left, up, upLeft []byte, limit uint32) uint32 {
	n := len(cur)
	if n == 0 {
		return 0
	}
	if !simdHasAVX2 || n < 16 {
		return simdPNGFilterPaethSADGeneric(dst, cur, left, up, upLeft, limit)
	}
	_ = dst[n-1]
	_ = left[n-1]
	_ = up[n-1]
	_ = upLeft[n-1]
	vecN := n &^ 15
	sad := pngFilterPaethSADAVX2(&dst[0], &cur[0], &left[0], &up[0], &upLeft[0], vecN, limit)
	if sad >= limit || vecN == n {
		return sad
	}
	return sad + simdPNGFilterPaethSADGeneric(dst[vecN:], cur[vecN:], left[vecN:], up[vecN:], upLeft[vecN:], limit-sad)
}

// simdFillSolid32 优先通过AVX2内核写入count个32位纯色像素
// 入参: dst 目标字节切片, px 32位像素, count 像素数
func simdFillSolid32(dst []byte, px uint32, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdFillSolid32Generic(dst, px, count)
		return
	}
	_ = dst[count*4-1]
	vec := count &^ 7
	fillSolid32AVX2(&dst[0], px, vec)
	if vec < count {
		simdFillSolid32Generic(dst[vec*4:], px, count-vec)
	}
}

// simdBlendSolidSpan 优先通过AVX2 8像素并行精确div255内核执行预乘纯色SrcOver合成
// 入参: dst 目标行字节切片, sr/sg/sb/sa 预乘颜色通道, count 像素数
func simdBlendSolidSpan(dst []byte, sr, sg, sb, sa uint8, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdBlendSolidSpanGeneric(dst, sr, sg, sb, sa, count)
		return
	}
	_ = dst[count*4-1]
	vec := count &^ 7
	srcRGBA := uint32(sr) | uint32(sg)<<8 | uint32(sb)<<16 | uint32(sa)<<24
	blendSolidSpanAVX2(&dst[0], srcRGBA, uint32(255-sa), vec)
	if vec < count {
		simdBlendSolidSpanGeneric(dst[vec*4:], sr, sg, sb, sa, count-vec)
	}
}

// simdBlitGlyphSolid 优先通过AVX2 8像素并行精确div255内核执行不透明纯色字形贴图合成
// 入参: dst 目标RGBA8行, alpha 覆盖率行, r/g/b 源颜色, count 像素数, dstOpaque 目标表面是否全不透明
func simdBlitGlyphSolid(dst, alpha []byte, r, g, b uint8, count int, dstOpaque bool) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdBlitGlyphSolidGeneric(dst, alpha, r, g, b, count, dstOpaque)
		return
	}
	_ = dst[count*4-1]
	_ = alpha[count-1]
	vec := count &^ 7
	srcRGBA := uint32(r) | uint32(g)<<8 | uint32(b)<<16 | 0xFF000000
	var opFlag uint32
	if dstOpaque {
		opFlag = 1
	}
	blitGlyphSolidAVX2(&dst[0], &alpha[0], srcRGBA, vec, opFlag)
	if vec < count {
		simdBlitGlyphSolidGeneric(dst[vec*4:], alpha[vec:], r, g, b, count-vec, dstOpaque)
	}
}

// simdBlendPremulRow 优先通过AVX2 8像素并行内核执行预乘RGBA8行SrcOver合成
// 入参: dst 目标行, src 源行, count 像素数, opByte 透明度字节[0..255]
func simdBlendPremulRow(dst, src []byte, count int, opByte uint32) {
	if count <= 0 || opByte == 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdBlendPremulRowGeneric(dst, src, count, opByte)
		return
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	vec := count &^ 7
	blendPremulRowAVX2(&dst[0], &src[0], vec, opByte)
	if vec < count {
		simdBlendPremulRowGeneric(dst[vec*4:], src[vec*4:], count-vec, opByte)
	}
}

// simdResampleHorizBilinearU16 优先通过AVX2内核执行2-tap双线性14位定点水平卷积
// 入参: sRow 源RGBA8行, taps 采样权重数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizBilinearU16(sRow []byte, taps []axisTap, hRow [][4]uint16, outN int) {
	if outN <= 0 {
		return
	}
	if !simdHasAVX2 || outN < 4 {
		simdResampleHorizBilinearU16Generic(sRow, taps, hRow, outN)
		return
	}
	_ = taps[outN*2-1]
	_ = hRow[outN-1]
	vec := outN &^ 3
	resampleHorizBilinearU16AVX2(&sRow[0], &taps[0], &hRow[0], vec)
	if vec < outN {
		simdResampleHorizBilinearU16Generic(sRow, taps[vec*2:], hRow[vec:], outN-vec)
	}
}

// simdWriteVertFixedRow 优先通过AVX2内核执行14位定点垂直卷积并输出RGBA8行
// 入参: dRow 目标RGBA8行, tapRows 垂直采样行数组, tapW 权重数组, nTaps 采样行数, outW 输出宽度, forceOpaque 是否强制不透明
func simdWriteVertFixedRow(dRow []byte, tapRows [][][4]uint16, tapW []uint32, nTaps, outW int, forceOpaque bool) {
	if outW <= 0 || nTaps <= 0 {
		return
	}
	if !simdHasAVX2 || outW < 4 || nTaps > 64 {
		simdWriteVertFixedRowGeneric(dRow, tapRows, tapW, nTaps, outW, forceOpaque)
		return
	}
	_ = dRow[outW*4-1]
	_ = tapRows[nTaps-1]
	_ = tapW[nTaps-1]
	var ptrs [64]*uint16
	for k := range nTaps {
		_ = tapRows[k][outW-1]
		ptrs[k] = &tapRows[k][0][0]
	}
	var opFlag uint32
	if forceOpaque {
		opFlag = 1
	}
	vec := outW &^ 3
	writeVertFixedRowAVX2(&dRow[0], &ptrs[0], &tapW[0], nTaps, vec, opFlag)
	if vec < outW {
		var tailRows [64][][4]uint16
		for k := range nTaps {
			tailRows[k] = tapRows[k][vec:]
		}
		simdWriteVertFixedRowGeneric(dRow[vec*4:], tailRows[:nTaps], tapW, nTaps, outW-vec, forceOpaque)
	}
}

// simdExtractRGBAMCU420Opaque 优先通过AVX2内核提取16x16不透明RGBA宏块为JPEG 4:2:0亮度与色度块
// 入参: pix 宏块左上角首像素切片, stride 行字节跨度, yBlocks/cb/cr 输出块
func simdExtractRGBAMCU420Opaque(pix []byte, stride int, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	if !simdHasAVX2 {
		simdExtractRGBAMCU420OpaqueGeneric(pix, stride, yBlocks, cb, cr)
		return
	}
	_ = pix[15*stride+63]
	extractRGBAMCU420OpaqueAVX2(&pix[0], stride, yBlocks, cb, cr)
}

// simdJPEGFDCTLLM 优先通过AVX2全寄存器内核执行8x8整数LLM FDCT
// 入参: b 8x8像素块指针
func simdJPEGFDCTLLM(b *[64]int32) {
	if !simdHasAVX2 {
		simdJPEGFDCTLLMGeneric(b)
		return
	}
	jpegFDCTLLMAVX2(b)
}

// simdRGBAAllOpaque 优先通过AVX2 128B/拍内核检查RGBA行像素是否全不透明
// 入参: row 4字节对齐的RGBA像素行字节切片
// 返回: bool 是否全不透明
func simdRGBAAllOpaque(row []byte) bool {
	n := len(row) &^ 3
	if !simdHasAVX2 || n < 32 {
		return simdRGBAAllOpaqueGeneric(row[:n])
	}
	vecN := n &^ 31
	if !rgbaAllOpaqueAVX2(&row[0], vecN) {
		return false
	}
	if vecN < n {
		return simdRGBAAllOpaqueGeneric(row[vecN:n])
	}
	return true
}
