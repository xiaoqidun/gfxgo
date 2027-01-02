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

//go:build amd64 && !purego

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

// packRGBAtoGray8AVX2 使用AVX2内核将灰度RGBA像素批量紧凑打包为8位灰度序列
//
//go:noescape
func packRGBAtoGray8AVX2(dst, src *byte, count int)

// unpackGray8ToRGBA8AVX2 使用AVX2内核将8位灰度行批量展开为不透明RGBA8行
//
//go:noescape
func unpackGray8ToRGBA8AVX2(dst, src *byte, count int)

// flateDecodeHuffFastAsm 使用amd64全寄存器与SSE2宽字拷贝内核执行DEFLATE Huffman高速解压热循环
//
//go:noescape
func flateDecodeHuffFastAsm(st *flateDecodeFastState)

// flateSlideHashAVX2 使用AVX2饱和减法将16位DEFLATE哈希表偏移整体滑移shift字节
//
//go:noescape
func flateSlideHashAVX2(tbl *uint16, n int, shift uint32)

// flateFastScanAsm 使用amd64全寄存器热循环执行Level 1..3快速LZ77匹配扫描与序列发射
//
//go:noescape
func flateFastScanAsm(st *flateFastScanState)

// flateBucket4ScanAsm 使用amd64全寄存器热循环执行Level 4..5紧凑64-bit 4路桶LZ77扫描与序列发射
//
//go:noescape
func flateBucket4ScanAsm(st *flateBucket4ScanState)

// flateChainScanAsm 使用amd64全寄存器热循环执行Level 6..9主链LZ77扫描、多步Lazy Match与序列发射
//
//go:noescape
func flateChainScanAsm(st *flateChainScanState)

// pngRowNoneSADAVX2 使用AVX2内核按64字节步进计算None滤波行带提前剪枝SAD
//
//go:noescape
func pngRowNoneSADAVX2(cur *byte, n int, limit uint32) uint32

// pngFilterSubUpSADAVX2 使用AVX2内核按64字节步进计算Sub或Up滤波并累计带剪枝SAD
//
//go:noescape
func pngFilterSubUpSADAVX2(dst, cur, ref *byte, n int, limit uint32) uint32

// pngFilterAvgFirstSADAVX2 使用AVX2内核按64字节步进计算首行Average滤波并累计带剪枝SAD
//
//go:noescape
func pngFilterAvgFirstSADAVX2(dst, cur, left *byte, n int, limit uint32) uint32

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

// blitGlyphRectSolidAVX2 使用AVX2内核整块执行不透明纯色字形2D矩形Alpha8覆盖率合成
//
//go:noescape
func blitGlyphRectSolidAVX2(dst *byte, dstStride int, alpha *byte, alphaStride int, srcRGBA uint32, w, h int, dstOpaque uint32)

// blitGlyphRectAlphaAVX2 使用AVX2内核整块执行半透明预乘纯色字形2D矩形Alpha8覆盖率SrcOver合成
//
//go:noescape
func blitGlyphRectAlphaAVX2(dst *byte, dstStride int, alpha *byte, alphaStride int, srcRGBA uint32, w, h int)

// blitGlyphRunSolidAVX2 使用AVX2单次调用批量执行多个已裁剪不透明纯色字形2D矩形合成
//
//go:noescape
func blitGlyphRunSolidAVX2(items *glyphBlitItem, count int, dstStride int, srcRGBA uint32, dstOpaque uint32)

// blendPremulRowAVX2 使用AVX2内核执行预乘RGBA8源行SrcOver合成
//
//go:noescape
func blendPremulRowAVX2(dst, src *byte, count int, opByte uint32)

// resampleHorizBilinearU16AVX2 使用AVX2内核执行12B紧凑2-tap双线性14位定点水平卷积
//
//go:noescape
func resampleHorizBilinearU16AVX2(sRow *byte, taps *horizBilinearTap, hRow *[4]uint16, outN int)

// writeVertFixedRowAVX2 使用AVX2内核执行14位定点垂直卷积并输出RGBA8行
//
//go:noescape
func writeVertFixedRowAVX2(dRow *byte, rowPtrs **uint16, tapW *uint32, nTaps, outW int, forceOpaque uint32)

// extractRGBAMCU420OpaqueAVX2 使用AVX2内核提取16x16不透明RGBA宏块为JPEG 4:2:0亮度与色度块
//
//go:noescape
func extractRGBAMCU420OpaqueAVX2(pix *byte, stride int, yBlocks *[4][64]int32, cb, cr *[64]int32)

// jpegFDCTLLMAVX2 使用AVX2 16-bit与VPMADDWD零栈帧内核执行8x8整数LLM正向离散余弦变换
//
//go:noescape
func jpegFDCTLLMAVX2(b *[64]int32)

// jpegQuantizeNaturalAVX2 使用AVX2 VPMULUDQ内核按自然序无除法量化8x8块并同步产出64-bit非零位图
//
//go:noescape
func jpegQuantizeNaturalAVX2(raw, half *int32, recip *uint32, dst *int16) uint64

// jpegFDCTQuantZigZagAVX2 使用AVX2融合单核执行FDCT、16-bit VPMULHUW无除法量化、全寄存器ZigZag重排并产出64-bit非零位图
//
//go:noescape
func jpegFDCTQuantZigZagAVX2(raw *int32, half16, recip16, shift16 *uint16, zz *int16) uint64

// rgbaAllOpaqueAVX2 使用AVX2内核检查RGBA像素行Alpha通道是否全为255
//
//go:noescape
func rgbaAllOpaqueAVX2(pix *byte, n int) bool

// ycbcr444RowToRGBAAVX2 使用AVX2内核将4:4:4/4:4:0行精确饱和打包为不透明RGBA8行
//
//go:noescape
func ycbcr444RowToRGBAAVX2(dst, yRow, cbRow, crRow *byte, count int)

// ycbcr42xRowToRGBAAVX2 使用AVX2内核将4:2:0/4:2:2单行色度对精确饱和打包为不透明RGBA8行
//
//go:noescape
func ycbcr42xRowToRGBAAVX2(dst, yRow, cbRow, crRow *byte, pairs int)

// ycbcr420DualRowToRGBAAVX2 使用AVX2内核将4:2:0双行共享色度对精确饱和打包为两行不透明RGBA8
//
//go:noescape
func ycbcr420DualRowToRGBAAVX2(dst0, dst1, yRow0, yRow1, cbRow, crRow *byte, pairs int)

// jpegMCU420ToRGBAAVX2 使用AVX2内核零拷贝将16x16的4:2:0 MCU四个亮度块与色度块单次直出不透明RGBA8
//
//go:noescape
func jpegMCU420ToRGBAAVX2(dst *byte, stride int, yBlk *uint8, cbBlk, crBlk *uint8)

// mipmap2x2RGBA8AVX2 使用AVX2内核按4输出像素步进精确计算2x2盒式平均降采样
//
//go:noescape
func mipmap2x2RGBA8AVX2(dst, r0, r1 *byte, count int)

// mipmap2x1RGBA8AVX2 使用AVX2内核按4输出像素步进精确计算水平2x1平均降采样
//
//go:noescape
func mipmap2x1RGBA8AVX2(dst, src *byte, count int)

// mipmap1x2RGBA8AVX2 使用AVX2内核按8输出像素步进精确计算垂直1x2平均降采样
//
//go:noescape
func mipmap1x2RGBA8AVX2(dst, r0, r1 *byte, count int)

// resampleHorizMultiU16AVX2 使用AVX2内核执行任意多tap非负14位定点水平卷积
//
//go:noescape
func resampleHorizMultiU16AVX2(sRow *byte, taps *axisTap, tapOff *int, tapLen *int, hRow *[4]uint16, outN int)

// jpegIDCTLLMAVX2 使用AVX2 8路32-bit定点Loeffler内核执行符合IEEE 1180精度的8x8二维IDCT，超安全幅值阈值时返回false回退int64实现
//
//go:noescape
func jpegIDCTLLMAVX2(src *int32, dst *uint8) bool

// blendPremulBg16x16AVX2 使用AVX2内核将16x16预乘RGBA8宏块与背景色单遍融合写入紧凑1024字节缓冲
//
//go:noescape
func blendPremulBg16x16AVX2(dst, src *byte, stride int, bgRGB uint32, white uint32)

// blendNRGBABg16x16AVX2 使用AVX2内核将16x16非预乘NRGBA8宏块与背景色融合或执行无溢出精确预乘
//
//go:noescape
func blendNRGBABg16x16AVX2(dst, src *byte, stride int, bgRGB uint32, hasBg uint32)

// blendSolidSpanModeAVX2 使用AVX2 8像素内核对纯色预乘RGBA8跨度执行Multiply/Screen/Darken/Lighten无除法合成，遇超亮目标像素提前返回已处理像素数
//
//go:noescape
func blendSolidSpanModeAVX2(dst *byte, srcRGBA uint32, count int, mode uint32) int

// blendRowModeAVX2 使用AVX2内核对预乘RGBA8像素行执行支持opByte的12种高频混合模式合成，遇超亮像素提前返回已处理像素数
//
//go:noescape
func blendRowModeAVX2(dst, src *byte, count int, opByte, mode uint32) int

// fillLinearGradSpanOpaqueAVX2 使用AVX2 VPGATHERDD按8像素步进填充不透明线性渐变Span
//
//go:noescape
func fillLinearGradSpanOpaqueAVX2(dst *byte, lut *uint32, tf, dtf int32, count int)

// fillLinearColorSpanRGBA8AVX2 使用AVX2 8像素内核按线性差分步进写出预乘RGBA8颜色Span
//
//go:noescape
func fillLinearColorSpanRGBA8AVX2(dst *byte, r0, g0, b0, a0, dr, dg, db, da float32, count int)

// fillLinearGradSpanSpreadAVX2 使用AVX2 8像素定点掩码/镜像内核填充Repeat/Reflect线性渐变Span
//
//go:noescape
func fillLinearGradSpanSpreadAVX2(dst *byte, lut *uint32, phase, dphase, reflect uint32, count int)

// fillRadialGradSpanSpreadAVX2 使用AVX2 4路双精度内核填充同心圆Repeat/Reflect径向渐变Span
//
//go:noescape
func fillRadialGradSpanSpreadAVX2(dst *byte, lut *uint32, rx, ry, m0, m3, invPeriod float64, reflect uint32, count int)

// fillSweepGradSpanAVX2 使用AVX2 4路有理逼近atan2内核填充扫描角渐变Span，遇±1e-8边界提前返回已完成像素数
//
//go:noescape
func fillSweepGradSpanAVX2(dst *byte, lut *uint32, p *sweepGradSpanParams, lx, ly float64, count int) int

// pngUnfilterUpAVX2 使用AVX2 32B VPADDB内核执行PNG Up行原地逆滤波
//
//go:noescape
func pngUnfilterUpAVX2(cur, prev *byte, n int)

// pngUnfilterSub3AVX2 使用SSE/AVX2 12B四像素前缀和内核执行bpp=3的PNG Sub行原地逆滤波
//
//go:noescape
func pngUnfilterSub3AVX2(cur *byte, n int) int

// pngUnfilterSub4AVX2 使用SSE/AVX2 16B四像素前缀和内核执行bpp=4的PNG Sub行原地逆滤波
//
//go:noescape
func pngUnfilterSub4AVX2(cur *byte, n int)

// pngUnfilterAvg3AVX2 使用SSE/AVX2 8-bit反码VPAVGB内核执行bpp=3的PNG Average行原地逆滤波
//
//go:noescape
func pngUnfilterAvg3AVX2(cur, prev *byte, n int) int

// pngUnfilterAvg4AVX2 使用SSE/AVX2 8-bit反码VPAVGB内核执行bpp=4的PNG Average行原地逆滤波
//
//go:noescape
func pngUnfilterAvg4AVX2(cur, prev *byte, n int)

// pngUnfilterPaeth3AVX2 使用SSE/AVX2 16-bit三通道并行无分支内核执行bpp=3的PNG Paeth行原地逆滤波
//
//go:noescape
func pngUnfilterPaeth3AVX2(cur, prev *byte, n int) int

// pngUnfilterPaeth4AVX2 使用SSE/AVX2 16-bit四通道并行无分支内核执行bpp=4的PNG Paeth行原地逆滤波
//
//go:noescape
func pngUnfilterPaeth4AVX2(cur, prev *byte, n int)

// flateMatchLenAVX2 使用AVX2 32B VPCMPEQB内核计算两段字节的最长公共前缀长度
//
//go:noescape
func flateMatchLenAVX2(a, b *byte, maxLen int) int

// flateWriteSeqsAsm 使用amd64全寄存器热循环与shortDistPack高速写出DEFLATE LZ77序列比特流
//
//go:noescape
func flateWriteSeqsAsm(st *flateWriteSeqsState)

// resampleHorizGray8BilinearU16AVX2 使用AVX2内核执行Gray8双线性14位定点水平卷积
//
//go:noescape
func resampleHorizGray8BilinearU16AVX2(sRow *byte, taps *horizBilinearTap, hRow *[4]uint16, outN int)

// resampleHorizGray8MultiU16AVX2 使用AVX2内核执行Gray8多tap非负14位定点水平卷积
//
//go:noescape
func resampleHorizGray8MultiU16AVX2(sRow *byte, taps *axisTap, tapOff *int, tapLen *int, hRow *[4]uint16, outN int)

// resampleHorizCubicI16AVX2 使用AVX2内核执行RGBA8双三次4-tap有符号14位定点水平卷积
//
//go:noescape
func resampleHorizCubicI16AVX2(sRow *byte, taps *horizCubicTap, hRow *[4]int16, outN int)

// writeVertCubicI16RowAVX2 使用AVX2内核执行双三次4-tap有符号定点垂直卷积并输出RGBA8行
//
//go:noescape
func writeVertCubicI16RowAVX2(dRow *byte, r0, r1, r2, r3 *[4]int16, tapW *int32, outW int, forceOpaque uint32)

// writeAlphaMaskFillAVX2 使用AVX2 32B内核向Alpha8掩码跨度填充固定覆盖率
//
//go:noescape
func writeAlphaMaskFillAVX2(dst *byte, n int, cov uint32)

// writeAlphaMaskMulAVX2 使用AVX2 16B内核将前序Alpha8掩码按精确div255乘以cov写入目标跨度
//
//go:noescape
func writeAlphaMaskMulAVX2(dst, prev *byte, n int, cov uint32)

// fillRadialGradSpanOpaqueAVX2 使用AVX2 4路双精度VSQRTPD与VPGATHERDD内核填充同心圆径向渐变Span
//
//go:noescape
func fillRadialGradSpanOpaqueAVX2(dst *byte, lut *uint32, rx, ry, m0, m3, scale, r1Sq float64, count int)

// jpegMCU420YCCKToCMYKAVX2 使用AVX2内核将16x16 4:2:0:4 YCCK MCU零拷贝直出标准CMYK像素块
//
//go:noescape
func jpegMCU420YCCKToCMYKAVX2(dst *byte, stride int, yBlk, cbBlk, crBlk, kBlk *uint8)

// unpackRGB24ToRGBA8AVX2 使用AVX2 VPSHUFB内核将RGB24扫描线批量展开为不透明RGBA8行
//
//go:noescape
func unpackRGB24ToRGBA8AVX2(dst, src *byte, count int)

// premulNRGBA8RowAVX2 使用AVX2精确div255内核将非预乘NRGBA8行批量预乘并返回是否全不透明
//
//go:noescape
func premulNRGBA8RowAVX2(dst, src *byte, count int) bool

// boxBlurVStepAVX2 使用AVX2 VPMULUDQ内核执行8字节步进垂直盒滤均值写出与累加器融合更新
//
//go:noescape
func boxBlurVStepAVX2(dst, addRow, subRow *byte, acc *uint32, n int, half, mul32 uint32)

// boxBlurVWriteAVX2 使用AVX2 VPMULUDQ内核执行8字节步进垂直盒滤均值写出输出
//
//go:noescape
func boxBlurVWriteAVX2(dst *byte, acc *uint32, n int, half, mul32 uint32)

// boxBlurVAccAddAVX2 使用AVX2 VPMOVZXBD内核将字节行批量累加至32-bit累加器
//
//go:noescape
func boxBlurVAccAddAVX2(acc *uint32, row *byte, n int)

// boxBlurVAccSubAVX2 使用AVX2 VPMOVZXBD内核从32-bit累加器批量减去字节行
//
//go:noescape
func boxBlurVAccSubAVX2(acc *uint32, row *byte, n int)

// boxBlurHRGBASpanAVX2 使用SSE/AVX2 4通道并行VPMULUDQ内核执行RGBA8水平盒滤单段滑窗
//
//go:noescape
func boxBlurHRGBASpanAVX2(dst, addSrc, subSrc *byte, acc *[4]uint32, count, addStep, subStep int, half, mul32 uint32)

// boxBlurHAlpha4RowsAVX2 使用AVX2 4路并行VPMULUDQ内核执行4行Alpha8水平盒滤单段滑窗
//
//go:noescape
func boxBlurHAlpha4RowsAVX2(args *boxBlurHAlpha4Args)

// extractAlphaRGBA8AVX2 使用AVX2 16像素步进内核提取RGBA8行Alpha通道
//
//go:noescape
func extractAlphaRGBA8AVX2(dst, src *byte, count int)

// extractBilinearAlphaRGBA8AVX2 使用AVX2 8像素步进VPSRLD/VPMULLD内核执行双行双线性Alpha提取
//
//go:noescape
func extractBilinearAlphaRGBA8AVX2(dst, r0, r1 *byte, count int, w00, w10, w01, w11 uint32)

// composeShadowOverRGBA8AVX2 使用AVX2 VPGATHERDD与精确div255内核执行阴影与源图SrcOver合成
//
//go:noescape
func composeShadowOverRGBA8AVX2(dst, src, mask *byte, lut *uint32, count int)

// composeInnerShadowRGBA8AVX2 使用AVX2 8像素VPGATHERDD与精确div255内核执行内阴影SrcAtop合成
//
//go:noescape
func composeInnerShadowRGBA8AVX2(dst, src, blurAlpha *byte, lut *uint32, count int)

// colorMatrixRGBA8RowAVX2 使用AVX2 4路双精度VMULPD/VADDPD内核逐像素执行无损5x4色彩矩阵变换
//
//go:noescape
func colorMatrixRGBA8RowAVX2(dst, src *byte, count int, km *colorMatrixKernel, invAlpha *float64)

// writeVertFixedGray8Row2AVX2 使用AVX2内核执行2-tap Gray8定点垂直卷积输出
//
//go:noescape
func writeVertFixedGray8Row2AVX2(dst *byte, r0, r1 *[4]uint16, w0, w1 uint32, count int)

// writeVertFixedGray8RowNAVX2 使用AVX2内核执行多tap Gray8定点垂直卷积输出
//
//go:noescape
func writeVertFixedGray8RowNAVX2(dst *byte, rows **[4]uint16, tapW *uint32, nTaps, count int)

// sampleAffineBilinearRGBA8AVX2 使用AVX2 2像素8通道内核执行16.16定点仿射双线性RGBA8采样
//
//go:noescape
func sampleAffineBilinearRGBA8AVX2(dst, src *byte, srcStride int, uFix, vFix, duFix, dvFix int64, count int, forceOpaque uint32)

// fillTwoCircleRadialGradSpanAVX2 使用AVX2 4路双精度VSQRTPD内核填充双圆径向渐变SpreadPad扫描行
//
//go:noescape
func fillTwoCircleRadialGradSpanAVX2(dst *byte, lut *uint32, p *twoCircleRadialSpanParams, lx, ly float64, count int)

// cmykToRGBA8RowAVX2 使用AVX2 8像素无除法VPMULHUW内核将CMYK像素行转换为不透明RGBA8行
//
//go:noescape
func cmykToRGBA8RowAVX2(dst, src *byte, count int)

// mipmapOddXRGBA8AVX2 使用AVX2 2像素VPMULUDQ无除法内核执行奇数宽RGBA8水平面积降采
//
//go:noescape
func mipmapOddXRGBA8AVX2(dst, src *byte, dstW int, half, mul32 uint32)

// mipmapOddYRGBA8AVX2 使用AVX2 16字节VPMULUDQ无除法内核执行奇数高三行RGBA8垂直面积降采
//
//go:noescape
func mipmapOddYRGBA8AVX2(dst, r0, r1, r2 *byte, nBytes int, w0, w1, w2, half, mul32 uint32)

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

// simdPackRGBAtoGray8 优先通过AVX2 16像素内核将灰度RGBA像素打包为8位灰度序列
// 入参: dst 输出Gray8切片, src 源RGBA切片, count 像素数
func simdPackRGBAtoGray8(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 16 {
		simdPackRGBAtoGray8Generic(dst, src, count)
		return
	}
	_ = dst[count-1]
	_ = src[count*4-1]
	vec := count &^ 15
	packRGBAtoGray8AVX2(&dst[0], &src[0], vec)
	if vec < count {
		simdPackRGBAtoGray8Generic(dst[vec:], src[vec*4:], count-vec)
	}
}

// simdUnpackGray8ToRGBA8 优先通过AVX2 8像素内核将8位灰度行展开为不透明RGBA8行
// 入参: dst 目标RGBA8切片, src 源Gray8切片, count 像素数
func simdUnpackGray8ToRGBA8(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdUnpackGray8ToRGBA8Generic(dst, src, count)
		return
	}
	_ = dst[count*4-1]
	_ = src[count-1]
	vec := count &^ 7
	unpackGray8ToRGBA8AVX2(&dst[0], &src[0], vec)
	if vec < count {
		simdUnpackGray8ToRGBA8Generic(dst[vec*4:], src[vec:], count-vec)
	}
}

// simdFlateDecodeHuffFast 调用amd64全寄存器汇编内核执行DEFLATE Huffman高速解压热循环
// 入参: st 解压状态
// 返回: bool 恒为true
func simdFlateDecodeHuffFast(st *flateDecodeFastState) bool {
	flateDecodeHuffFastAsm(st)
	return true
}

// simdFlateSlideHash 优先通过AVX2 VPSUBUSW内核滑移16位DEFLATE哈希表偏移
// 入参: tbl 待滑移哈希表切片, shift 滑窗字节数
func simdFlateSlideHash(tbl []uint16, shift uint16) {
	n := len(tbl)
	if n == 0 || shift == 0 {
		return
	}
	if !simdHasAVX2 || n < 32 {
		simdFlateSlideHashGeneric(tbl, shift)
		return
	}
	vec := n &^ 31
	flateSlideHashAVX2(&tbl[0], vec, uint32(shift))
	if vec < n {
		simdFlateSlideHashGeneric(tbl[vec:], shift)
	}
}

// simdFlateFastScan 调用amd64全寄存器汇编内核执行Level 1..3快速LZ77扫描与序列发射
// 入参: st 扫描状态
// 返回: bool 恒为true
func simdFlateFastScan(st *flateFastScanState) bool {
	flateFastScanAsm(st)
	return true
}

// simdFlateBucket4Scan 调用amd64全寄存器汇编内核执行Level 4..5紧凑64-bit 4路桶LZ77扫描与序列发射
// 入参: st 扫描状态
// 返回: bool 恒为true
func simdFlateBucket4Scan(st *flateBucket4ScanState) bool {
	flateBucket4ScanAsm(st)
	return true
}

// simdFlateChainScan 调用amd64全寄存器汇编内核执行Level 6..9主链LZ77扫描与序列发射
// 入参: st 扫描状态
// 返回: bool 恒为true
func simdFlateChainScan(st *flateChainScanState) bool {
	flateChainScanAsm(st)
	return true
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

// simdPNGFilterAvgFirstSAD 优先通过AVX2内核计算首行Average滤波与带提前剪枝的SAD
// 入参: dst 输出差分切片, cur 当前切片, left 左参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGFilterAvgFirstSAD(dst, cur, left []byte, limit uint32) uint32 {
	n := len(cur)
	if n == 0 {
		return 0
	}
	if !simdHasAVX2 || n < 32 {
		return simdPNGFilterAvgFirstSADGeneric(dst, cur, left, limit)
	}
	_ = dst[n-1]
	_ = left[n-1]
	vecN := n &^ 31
	sad := pngFilterAvgFirstSADAVX2(&dst[0], &cur[0], &left[0], vecN, limit)
	if sad >= limit || vecN == n {
		return sad
	}
	return sad + simdPNGFilterAvgFirstSADGeneric(dst[vecN:], cur[vecN:], left[vecN:], limit-sad)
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

// simdBlitGlyphRectSolid 优先通过AVX2整块2D内核（含白底零乘法快路径、VPMULHUW精确div255与4px/1px尾段）执行不透明纯色字形矩形合成
// 入参: dst 目标矩形左上角切片, dstStride 目标行字节跨度, alpha 源矩形左上角切片, alphaStride 源行字节跨度, r/g/b 源颜色, w 宽度, h 高度, dstOpaque 目标表面是否全不透明
func simdBlitGlyphRectSolid(dst []byte, dstStride int, alpha []byte, alphaStride int, r, g, b uint8, w, h int, dstOpaque bool) {
	if w <= 0 || h <= 0 {
		return
	}
	if !simdHasAVX2 {
		simdBlitGlyphRectSolidGeneric(dst, dstStride, alpha, alphaStride, r, g, b, w, h, dstOpaque)
		return
	}
	_ = dst[(h-1)*dstStride+w*4-1]
	_ = alpha[(h-1)*alphaStride+w-1]
	srcRGBA := uint32(r) | uint32(g)<<8 | uint32(b)<<16 | 0xFF000000
	var opFlag uint32
	if dstOpaque {
		opFlag = 1
	}
	blitGlyphRectSolidAVX2(&dst[0], dstStride, &alpha[0], alphaStride, srcRGBA, w, h, opFlag)
}

// simdBlitGlyphRectAlpha 优先通过AVX2整块2D内核执行半透明预乘纯色字形矩形SrcOver合成
// 入参: dst 目标矩形左上角切片, dstStride 目标行字节跨度, alpha 源矩形左上角切片, alphaStride 源行字节跨度, sr/sg/sb/sa 源预乘RGBA, w 宽度, h 高度
func simdBlitGlyphRectAlpha(dst []byte, dstStride int, alpha []byte, alphaStride int, sr, sg, sb, sa uint8, w, h int) {
	if w <= 0 || h <= 0 || sa == 0 {
		return
	}
	if !simdHasAVX2 {
		simdBlitGlyphRectAlphaGeneric(dst, dstStride, alpha, alphaStride, sr, sg, sb, sa, w, h)
		return
	}
	_ = dst[(h-1)*dstStride+w*4-1]
	_ = alpha[(h-1)*alphaStride+w-1]
	srcRGBA := uint32(sr) | uint32(sg)<<8 | uint32(sb)<<16 | uint32(sa)<<24
	blitGlyphRectAlphaAVX2(&dst[0], dstStride, &alpha[0], alphaStride, srcRGBA, w, h)
}

// simdBlitGlyphRunSolid 优先通过AVX2单次调用批量贴图多个已裁剪不透明纯色字形以消除重复常量加载与VZEROUPPER开销
// 入参: items 待贴图字形项切片, dstStride 目标行字节跨度, r/g/b 源不透明RGB, dstOpaque 目标表面是否全不透明
func simdBlitGlyphRunSolid(items []glyphBlitItem, dstStride int, r, g, b uint8, dstOpaque bool) {
	n := len(items)
	if n == 0 {
		return
	}
	if !simdHasAVX2 {
		simdBlitGlyphRunSolidGeneric(items, dstStride, r, g, b, dstOpaque)
		return
	}
	srcRGBA := uint32(r) | uint32(g)<<8 | uint32(b)<<16 | 0xFF000000
	var opFlag uint32
	if dstOpaque {
		opFlag = 1
	}
	blitGlyphRunSolidAVX2(&items[0], n, dstStride, srcRGBA, opFlag)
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

// simdResampleHorizBilinearU16 优先通过AVX2 12B紧凑tap内核执行2-tap双线性14位定点水平卷积
// 入参: sRow 源RGBA8行, taps 12B紧凑采样权重数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizBilinearU16(sRow []byte, taps []horizBilinearTap, hRow [][4]uint16, outN int) {
	if outN <= 0 {
		return
	}
	if !simdHasAVX2 || outN < 4 {
		simdResampleHorizBilinearU16Generic(sRow, taps, hRow, outN)
		return
	}
	_ = taps[outN-1]
	_ = hRow[outN-1]
	vec := outN &^ 3
	resampleHorizBilinearU16AVX2(&sRow[0], &taps[0], &hRow[0], vec)
	if vec < outN {
		simdResampleHorizBilinearU16Generic(sRow, taps[vec:], hRow[vec:], outN-vec)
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

// simdJPEGQuantizeNatural 优先通过AVX2内核按自然序无除法量化8x8块并产出64-bit非零位图
// 入参: raw 8x8 FDCT系数块, half 自然序半步长表, recip 自然序32位倒数表, dst 自然序int16量化输出
// 返回: uint64 64-bit自然序非零位图
func simdJPEGQuantizeNatural(raw *[64]int32, half *[64]int32, recip *[64]uint32, dst *[64]int16) uint64 {
	if !simdHasAVX2 {
		return simdJPEGQuantizeNaturalGeneric(raw, half, recip, dst)
	}
	return jpegQuantizeNaturalAVX2(&raw[0], &half[0], &recip[0], &dst[0])
}

// simdJPEGFDCTQuantZigZag 优先通过AVX2融合单核执行FDCT、16-bit量化与ZigZag直出并产出64-bit ZigZag非零位图
// 入参: raw 8x8电平平移像素块, qt 量化表, zz ZigZag序量化输出块
// 返回: uint64 64-bit ZigZag序非零位图
func simdJPEGFDCTQuantZigZag(raw *[64]int32, qt *jpegQuantTable, zz *[64]int16) uint64 {
	if !simdHasAVX2 {
		return simdJPEGFDCTQuantZigZagGeneric(raw, qt, zz)
	}
	return jpegFDCTQuantZigZagAVX2(&raw[0], &qt.natHalf16[0], &qt.natRecip16[0], &qt.natShift16[0], &zz[0])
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

// simdYCbCr444RowToRGBA 优先通过AVX2精确饱和打包内核转换4:4:4/4:4:0行至不透明RGBA8行
// 入参: dst 目标RGBA8行, yRow 亮度行, cbRow Cb行, crRow Cr行, count 像素数
func simdYCbCr444RowToRGBA(dst, yRow, cbRow, crRow []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdYCbCr444RowToRGBAGeneric(dst, yRow, cbRow, crRow, count)
		return
	}
	_ = dst[count*4-1]
	_ = yRow[count-1]
	_ = cbRow[count-1]
	_ = crRow[count-1]
	vec := count &^ 7
	ycbcr444RowToRGBAAVX2(&dst[0], &yRow[0], &cbRow[0], &crRow[0], vec)
	if vec < count {
		simdYCbCr444RowToRGBAGeneric(dst[vec*4:], yRow[vec:], cbRow[vec:], crRow[vec:], count-vec)
	}
}

// simdYCbCr42xRowToRGBA 优先通过AVX2精确饱和打包内核转换4:2:0/4:2:2单行色度对至不透明RGBA8行
// 入参: dst 目标RGBA8行, yRow 亮度行, cbRow Cb行, crRow Cr行, pairs 色度对数
func simdYCbCr42xRowToRGBA(dst, yRow, cbRow, crRow []byte, pairs int) {
	if pairs <= 0 {
		return
	}
	if !simdHasAVX2 || pairs < 8 {
		simdYCbCr42xRowToRGBAGeneric(dst, yRow, cbRow, crRow, pairs)
		return
	}
	_ = dst[pairs*8-1]
	_ = yRow[pairs*2-1]
	_ = cbRow[pairs-1]
	_ = crRow[pairs-1]
	vec := pairs &^ 7
	ycbcr42xRowToRGBAAVX2(&dst[0], &yRow[0], &cbRow[0], &crRow[0], vec)
	if vec < pairs {
		simdYCbCr42xRowToRGBAGeneric(dst[vec*8:], yRow[vec*2:], cbRow[vec:], crRow[vec:], pairs-vec)
	}
}

// simdYCbCr420DualRowToRGBA 优先通过AVX2双行共享色度精确饱和打包内核转换4:2:0两行至不透明RGBA8
// 入参: dst0 偶行RGBA8, dst1 奇行RGBA8, yRow0 偶行亮度, yRow1 奇行亮度, cbRow 共享Cb行, crRow 共享Cr行, pairs 色度对数
func simdYCbCr420DualRowToRGBA(dst0, dst1, yRow0, yRow1, cbRow, crRow []byte, pairs int) {
	if pairs <= 0 {
		return
	}
	if !simdHasAVX2 || pairs < 8 {
		simdYCbCr420DualRowToRGBAGeneric(dst0, dst1, yRow0, yRow1, cbRow, crRow, pairs)
		return
	}
	_ = dst0[pairs*8-1]
	_ = dst1[pairs*8-1]
	_ = yRow0[pairs*2-1]
	_ = yRow1[pairs*2-1]
	_ = cbRow[pairs-1]
	_ = crRow[pairs-1]
	vec := pairs &^ 7
	ycbcr420DualRowToRGBAAVX2(&dst0[0], &dst1[0], &yRow0[0], &yRow1[0], &cbRow[0], &crRow[0], vec)
	if vec < pairs {
		simdYCbCr420DualRowToRGBAGeneric(dst0[vec*8:], dst1[vec*8:], yRow0[vec*2:], yRow1[vec*2:], cbRow[vec:], crRow[vec:], pairs-vec)
	}
}

// simdJPEGMCU420ToRGBA 优先使用AVX2单次直出16x16的4:2:0 MCU不透明RGBA8像素块
// 入参: dst 目标MCU左上角起始切片, stride 行跨度, yBlk 四个8x8亮度块, cbBlk/crBlk 8x8色度块
func simdJPEGMCU420ToRGBA(dst []byte, stride int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8) {
	if !simdHasAVX2 {
		simdJPEGMCU420ToRGBAGeneric(dst, stride, yBlk, cbBlk, crBlk)
		return
	}
	_ = dst[15*stride+63]
	jpegMCU420ToRGBAAVX2(&dst[0], stride, &yBlk[0][0], &cbBlk[0], &crBlk[0])
}

// simdMipmap2x2RGBA8 优先通过AVX2内核精确计算2x2盒式平均降采样
// 入参: dst 输出RGBA8行, r0 偶数源行, r1 奇数源行, count 输出像素数
func simdMipmap2x2RGBA8(dst, r0, r1 []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 4 {
		simdMipmap2x2RGBA8Generic(dst, r0, r1, count)
		return
	}
	_ = dst[count*4-1]
	_ = r0[count*8-1]
	_ = r1[count*8-1]
	vec := count &^ 3
	mipmap2x2RGBA8AVX2(&dst[0], &r0[0], &r1[0], vec)
	if vec < count {
		simdMipmap2x2RGBA8Generic(dst[vec*4:], r0[vec*8:], r1[vec*8:], count-vec)
	}
}

// simdMipmap2x1RGBA8 优先通过AVX2内核精确计算水平2x1平均降采样
// 入参: dst 输出RGBA8行, src 源行, count 输出像素数
func simdMipmap2x1RGBA8(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 4 {
		simdMipmap2x1RGBA8Generic(dst, src, count)
		return
	}
	_ = dst[count*4-1]
	_ = src[count*8-1]
	vec := count &^ 3
	mipmap2x1RGBA8AVX2(&dst[0], &src[0], vec)
	if vec < count {
		simdMipmap2x1RGBA8Generic(dst[vec*4:], src[vec*8:], count-vec)
	}
}

// simdMipmap1x2RGBA8 优先通过AVX2内核精确计算垂直1x2平均降采样
// 入参: dst 输出RGBA8行, r0 偶数源行, r1 奇数源行, count 输出像素数
func simdMipmap1x2RGBA8(dst, r0, r1 []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdMipmap1x2RGBA8Generic(dst, r0, r1, count)
		return
	}
	_ = dst[count*4-1]
	_ = r0[count*4-1]
	_ = r1[count*4-1]
	vec := count &^ 7
	mipmap1x2RGBA8AVX2(&dst[0], &r0[0], &r1[0], vec)
	if vec < count {
		simdMipmap1x2RGBA8Generic(dst[vec*4:], r0[vec*4:], r1[vec*4:], count-vec)
	}
}

// simdResampleHorizMultiU16 优先通过AVX2内核执行多tap非负14位定点水平卷积
// 入参: sRow 源RGBA8行, taps 权重数组, tapOff 偏移数组, tapLen 长度数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizMultiU16(sRow []byte, taps []axisTap, tapOff, tapLen []int, hRow [][4]uint16, outN int) {
	if outN <= 0 || len(taps) == 0 {
		return
	}
	if !simdHasAVX2 {
		simdResampleHorizMultiU16Generic(sRow, taps, tapOff, tapLen, hRow, outN)
		return
	}
	_ = hRow[outN-1]
	_ = tapOff[outN-1]
	_ = tapLen[outN-1]
	resampleHorizMultiU16AVX2(&sRow[0], &taps[0], &tapOff[0], &tapLen[0], &hRow[0], outN)
}

// simdJPEGIDCTLLM 优先通过AVX2 8路Loeffler内核执行符合IEEE 1180精度的8x8二维IDCT
// 入参: src 自然序反量化8x8系数, dst 输出8x8字节块
// 返回: bool 是否由SIMD内核完成
func simdJPEGIDCTLLM(src *[64]int32, dst *[64]uint8) bool {
	if !simdHasAVX2 {
		return false
	}
	return jpegIDCTLLMAVX2(&src[0], &dst[0])
}

// simdBlendPremulBg16x16 优先通过AVX2内核将16x16预乘RGBA8宏块与背景色单遍融合写入紧凑1024字节缓冲
// 入参: dst 目标1024字节缓冲, src 宏块左上角起点切片, stride 源行跨度, bgRGB 打包背景色, white 是否纯白背景
func simdBlendPremulBg16x16(dst, src []byte, stride int, bgRGB uint32, white bool) {
	if !simdHasAVX2 {
		simdBlendPremulBg16x16Generic(dst, src, stride, bgRGB, white)
		return
	}
	_ = dst[1023]
	_ = src[15*stride+63]
	var wFlag uint32
	if white {
		wFlag = 1
	}
	blendPremulBg16x16AVX2(&dst[0], &src[0], stride, bgRGB, wFlag)
}

// simdBlendNRGBABg16x16 优先通过AVX2内核将16x16非预乘NRGBA8宏块与背景色融合或执行精确预乘
// 入参: dst 目标1024字节缓冲, src 宏块左上角起点切片, stride 源行跨度, bgRGB 打包背景色, hasBg 是否启用背景色
func simdBlendNRGBABg16x16(dst, src []byte, stride int, bgRGB uint32, hasBg bool) {
	if !simdHasAVX2 {
		simdBlendNRGBABg16x16Generic(dst, src, stride, bgRGB, hasBg)
		return
	}
	_ = dst[1023]
	_ = src[15*stride+63]
	var bgFlag uint32
	if hasBg {
		bgFlag = 1
	}
	blendNRGBABg16x16AVX2(&dst[0], &src[0], stride, bgRGB, bgFlag)
}

// simdBlendSolidSpanMode 优先通过AVX2 8像素无除法内核执行纯色Multiply/Screen/Darken/Lighten混合，遇超亮像素自动分段回退精确标量
// 入参: dst 目标行起始切片, sr/sg/sb/sa 预乘纯色通道, count 像素数, mode 混合模式
func simdBlendSolidSpanMode(dst []byte, sr, sg, sb, sa uint8, count int, mode BlendMode) {
	if count <= 0 || sa == 0 {
		return
	}
	var m uint32
	switch mode {
	case BlendMultiply:
		m = 0
	case BlendScreen:
		m = 1
	case BlendDarken:
		m = 2
	case BlendLighten:
		m = 3
	default:
		simdBlendSolidSpanModeGeneric(dst, sr, sg, sb, sa, count, mode)
		return
	}
	if !simdHasAVX2 || count < 8 || sr > sa || sg > sa || sb > sa {
		simdBlendSolidSpanModeGeneric(dst, sr, sg, sb, sa, count, mode)
		return
	}
	_ = dst[count*4-1]
	srcRGBA := uint32(sr) | uint32(sg)<<8 | uint32(sb)<<16 | uint32(sa)<<24
	i := 0
	for i+8 <= count {
		remVec := (count - i) &^ 7
		done := blendSolidSpanModeAVX2(&dst[i*4], srcRGBA, remVec, m)
		i += done
		if done < remVec {
			simdBlendSolidSpanModeGeneric(dst[i*4:], sr, sg, sb, sa, 8, mode)
			i += 8
		}
	}
	if i < count {
		simdBlendSolidSpanModeGeneric(dst[i*4:], sr, sg, sb, sa, count-i, mode)
	}
}

// simdBlendRowMode 优先通过AVX2内核对RGBA8预乘行执行支持opByte的12种高频混合模式合成，遇超亮像素自动分段回退精确标量
// 入参: dst 目标行, src 源行, count 像素数, opByte 透明度缩放[1..255], mode 混合模式
func simdBlendRowMode(dst, src []byte, count int, opByte uint32, mode BlendMode) {
	if count <= 0 || opByte == 0 {
		return
	}
	var m uint32
	step := 8
	switch mode {
	case BlendMultiply:
		m = 0
	case BlendScreen:
		m = 1
	case BlendDarken:
		m = 2
	case BlendLighten:
		m = 3
	case BlendOverlay:
		m = 4
		step = 2
	case BlendHardLight:
		m = 5
		step = 2
	case BlendDifference:
		m = 6
		step = 2
	case BlendExclusion:
		m = 7
		step = 2
	case BlendDstOver:
		m = 8
	case BlendSrcIn:
		m = 9
	case BlendDstIn:
		m = 10
	case BlendSrcAtop:
		m = 11
		step = 2
	default:
		simdBlendRowModeGeneric(dst, src, count, opByte, mode)
		return
	}
	if !simdHasAVX2 || count < step {
		simdBlendRowModeGeneric(dst, src, count, opByte, mode)
		return
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	mask := ^(step - 1)
	i := 0
	for i+step <= count {
		remVec := (count - i) & mask
		done := blendRowModeAVX2(&dst[i*4], &src[i*4], remVec, opByte, m)
		i += done
		if done < remVec {
			simdBlendRowModeGeneric(dst[i*4:], src[i*4:], step, opByte, mode)
			i += step
		}
	}
	if i < count {
		simdBlendRowModeGeneric(dst[i*4:], src[i*4:], count-i, opByte, mode)
	}
}

// simdFillLinearGradSpanOpaque 优先通过AVX2内核按8像素步进填充不透明线性渐变Span
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, tf 初始定点位置, dtf 步进增量, count 像素数
func simdFillLinearGradSpanOpaque(dst []byte, lut *[1024]uint32, tf, dtf int32, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdFillLinearGradSpanOpaqueGeneric(dst, lut, tf, dtf, count)
		return
	}
	_ = dst[count*4-1]
	vec := count &^ 7
	fillLinearGradSpanOpaqueAVX2(&dst[0], &lut[0], tf, dtf, vec)
	if vec < count {
		simdFillLinearGradSpanOpaqueGeneric(dst[vec*4:], lut, tf+int32(vec)*dtf, dtf, count-vec)
	}
}

// simdFillLinearColorSpanRGBA8 优先通过AVX2 8/4像素内核按线性差分步进写出预乘RGBA8颜色Span
// 入参: dst 目标RGBA8起始切片, r0/g0/b0/a0 255缩放起始预乘通道, dr/dg/db/da 单像素增量, count 像素数
func simdFillLinearColorSpanRGBA8(dst []byte, r0, g0, b0, a0, dr, dg, db, da float32, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 4 {
		simdFillLinearColorSpanRGBA8Generic(dst, r0, g0, b0, a0, dr, dg, db, da, count)
		return
	}
	_ = dst[count*4-1]
	vec := count &^ 3
	fillLinearColorSpanRGBA8AVX2(&dst[0], r0, g0, b0, a0, dr, dg, db, da, vec)
	if vec < count {
		fv := float32(vec)
		simdFillLinearColorSpanRGBA8Generic(dst[vec*4:], r0+fv*dr, g0+fv*dg, b0+fv*db, a0+fv*da, dr, dg, db, da, count-vec)
	}
}

// simdFillLinearGradSpanSpread 优先通过AVX2 8像素定点掩码/镜像内核填充Repeat/Reflect线性渐变Span
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, phase 初始相位, dphase 步进增量, reflect 是否镜像反射, count 像素数
func simdFillLinearGradSpanSpread(dst []byte, lut *[1024]uint32, phase, dphase uint32, reflect bool, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdFillLinearGradSpanSpreadGeneric(dst, lut, phase, dphase, reflect, count)
		return
	}
	_ = dst[count*4-1]
	var rFlag uint32
	if reflect {
		rFlag = 1
	}
	vec := count &^ 7
	fillLinearGradSpanSpreadAVX2(&dst[0], &lut[0], phase, dphase, rFlag, vec)
	if vec < count {
		simdFillLinearGradSpanSpreadGeneric(dst[vec*4:], lut, phase+uint32(vec)*dphase, dphase, reflect, count-vec)
	}
}

// simdFillRadialGradSpanSpread 优先通过AVX2 4路双精度内核填充同心圆Repeat/Reflect径向渐变Span
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, rx/ry 初始相对中心坐标, m0/m3 步进增量, invPeriod 周期倒数, reflect 是否镜像反射, count 像素数
func simdFillRadialGradSpanSpread(dst []byte, lut *[1024]uint32, rx, ry, m0, m3, invPeriod float64, reflect bool, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 4 {
		simdFillRadialGradSpanSpreadGeneric(dst, lut, rx, ry, m0, m3, invPeriod, reflect, count)
		return
	}
	_ = dst[count*4-1]
	var rFlag uint32
	if reflect {
		rFlag = 1
	}
	vec := count &^ 3
	fillRadialGradSpanSpreadAVX2(&dst[0], &lut[0], rx, ry, m0, m3, invPeriod, rFlag, vec)
	if vec < count {
		fv := float64(vec)
		simdFillRadialGradSpanSpreadGeneric(dst[vec*4:], lut, rx+fv*m0, ry+fv*m3, m0, m3, invPeriod, reflect, count-vec)
	}
}

// simdFillSweepGradSpan 优先通过AVX2 4路有理逼近atan2内核填充扫描角渐变Span，边界±1e-8像素精确回退标量保0像素差异
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, p 扫描角渐变参数, lx/ly 初始相对圆心坐标, count 像素数
func simdFillSweepGradSpan(dst []byte, lut *[1024]uint32, p *sweepGradSpanParams, lx, ly float64, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 4 {
		simdFillSweepGradSpanGeneric(dst, lut, p, lx, ly, count)
		return
	}
	_ = dst[count*4-1]
	i := 0
	for i+4 <= count {
		remVec := (count - i) &^ 3
		fi := float64(i)
		done := fillSweepGradSpanAVX2(&dst[i*4], &lut[0], p, lx+fi*p.m0, ly+fi*p.m3, remVec)
		i += done
		if done < remVec {
			fj := float64(i)
			simdFillSweepGradSpanGeneric(dst[i*4:], lut, p, lx+fj*p.m0, ly+fj*p.m3, 4)
			i += 4
		}
	}
	if i < count {
		fi := float64(i)
		simdFillSweepGradSpanGeneric(dst[i*4:], lut, p, lx+fi*p.m0, ly+fi*p.m3, count-i)
	}
}

// simdPNGUnfilterUp 优先通过AVX2 32B VPADDB内核执行PNG Up行原地逆滤波
// 入参: cur 当前行切片, prev 上一行切片
func simdPNGUnfilterUp(cur, prev []byte) {
	n := len(cur)
	if n == 0 {
		return
	}
	if !simdHasAVX2 || n < 32 {
		simdPNGUnfilterUpGeneric(cur, prev)
		return
	}
	_ = prev[n-1]
	vecN := n &^ 31
	pngUnfilterUpAVX2(&cur[0], &prev[0], vecN)
	if vecN < n {
		simdPNGUnfilterUpGeneric(cur[vecN:], prev[vecN:])
	}
}

// simdPNGUnfilterSub 优先通过AVX2前缀和内核执行bpp=3/4的PNG Sub行原地逆滤波
// 入参: cur 当前行切片, bpp 每像素字节数
func simdPNGUnfilterSub(cur []byte, bpp int) {
	n := len(cur)
	if n <= bpp {
		return
	}
	if simdHasAVX2 {
		if bpp == 4 && n >= 16 {
			vecN := n &^ 15
			pngUnfilterSub4AVX2(&cur[0], vecN)
			for i := vecN; i < n; i++ {
				cur[i] += cur[i-4]
			}
			return
		}
		if bpp == 3 && n >= 16 {
			done := pngUnfilterSub3AVX2(&cur[0], n)
			for i := done; i < n; i++ {
				cur[i] += cur[i-3]
			}
			return
		}
	}
	simdPNGUnfilterSubGeneric(cur, bpp)
}

// simdPNGUnfilterAvg 优先通过AVX2反码VPAVGB内核执行bpp=3/4的PNG Average行原地逆滤波
// 入参: cur 当前行切片, prev 上一行切片(与cur等长), bpp 每像素字节数
func simdPNGUnfilterAvg(cur, prev []byte, bpp int) {
	n := len(cur)
	if n == 0 {
		return
	}
	if simdHasAVX2 {
		if bpp == 4 && n >= 16 {
			_ = prev[n-1]
			vecN := n &^ 15
			pngUnfilterAvg4AVX2(&cur[0], &prev[0], vecN)
			for i := vecN; i < n; i++ {
				cur[i] += byte((uint16(cur[i-4]) + uint16(prev[i])) >> 1)
			}
			return
		}
		if bpp == 3 && n >= 16 {
			_ = prev[n-1]
			done := pngUnfilterAvg3AVX2(&cur[0], &prev[0], n)
			for i := done; i < n; i++ {
				cur[i] += byte((uint16(cur[i-3]) + uint16(prev[i])) >> 1)
			}
			return
		}
	}
	simdPNGUnfilterAvgGeneric(cur, prev, bpp)
}

// simdPNGUnfilterPaeth 优先通过AVX2通道并行无分支内核执行bpp=3/4的PNG Paeth行原地逆滤波
// 入参: cur 当前行切片, prev 上一行切片(与cur等长), bpp 每像素字节数
func simdPNGUnfilterPaeth(cur, prev []byte, bpp int) {
	n := len(cur)
	if n == 0 {
		return
	}
	if simdHasAVX2 {
		if bpp == 4 && n >= 8 {
			_ = prev[n-1]
			vecN := n &^ 3
			pngUnfilterPaeth4AVX2(&cur[0], &prev[0], vecN)
			for i := vecN; i < n; i++ {
				cur[i] += paethPredictorBranchless(cur[i-4], prev[i], prev[i-4])
			}
			return
		}
		if bpp == 3 && n >= 7 {
			_ = prev[n-1]
			done := pngUnfilterPaeth3AVX2(&cur[0], &prev[0], n)
			for i := done; i < n; i++ {
				cur[i] += paethPredictorBranchless(cur[i-3], prev[i], prev[i-3])
			}
			return
		}
	}
	simdPNGUnfilterPaethGeneric(cur, prev, bpp)
}

// simdFlateMatchLen 优先通过AVX2 32B VPCMPEQB内核计算两段切片最长公共前缀长度
// 入参: a 历史起始切片, b 当前起始切片, maxLen 最大比较长度
// 返回: int 公共前缀长度
func simdFlateMatchLen(a, b []byte, maxLen int) int {
	if maxLen <= 0 {
		return 0
	}
	if !simdHasAVX2 || maxLen < 32 {
		return simdFlateMatchLenGeneric(a, b, maxLen)
	}
	_ = a[maxLen-1]
	_ = b[maxLen-1]
	return flateMatchLenAVX2(&a[0], &b[0], maxLen)
}

// simdFlateWriteSeqs 在amd64平台调用全寄存器汇编热循环写出DEFLATE LZ77序列
// 入参: st 序列比特流游标与查表状态
// 返回: bool 是否由汇编内核处理
func simdFlateWriteSeqs(st *flateWriteSeqsState) bool {
	flateWriteSeqsAsm(st)
	return true
}

// simdResampleHorizGray8BilinearU16 优先通过AVX2内核执行Gray8双线性14位定点水平卷积
// 入参: sRow 8位灰度源行, taps 12B紧凑采样权重数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizGray8BilinearU16(sRow []byte, taps []horizBilinearTap, hRow [][4]uint16, outN int) {
	if outN <= 0 {
		return
	}
	if !simdHasAVX2 || outN < 4 {
		simdResampleHorizGray8BilinearU16Generic(sRow, taps, hRow, outN)
		return
	}
	_ = taps[outN-1]
	_ = hRow[outN-1]
	vec := outN &^ 3
	resampleHorizGray8BilinearU16AVX2(&sRow[0], &taps[0], &hRow[0], vec)
	if vec < outN {
		simdResampleHorizGray8BilinearU16Generic(sRow, taps[vec:], hRow[vec:], outN-vec)
	}
}

// simdResampleHorizGray8MultiU16 优先通过AVX2内核执行Gray8多tap非负14位定点水平卷积
// 入参: sRow 8位灰度源行, taps 权重数组, tapOff 偏移数组, tapLen 长度数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizGray8MultiU16(sRow []byte, taps []axisTap, tapOff, tapLen []int, hRow [][4]uint16, outN int) {
	if outN <= 0 || len(taps) == 0 {
		return
	}
	if !simdHasAVX2 {
		simdResampleHorizGray8MultiU16Generic(sRow, taps, tapOff, tapLen, hRow, outN)
		return
	}
	_ = hRow[outN-1]
	_ = tapOff[outN-1]
	_ = tapLen[outN-1]
	resampleHorizGray8MultiU16AVX2(&sRow[0], &taps[0], &tapOff[0], &tapLen[0], &hRow[0], outN)
}

// simdResampleHorizCubicI16 优先通过AVX2内核执行RGBA8双三次有符号14位定点水平卷积
// 入参: sRow 源RGBA8行, taps 24B紧凑双三次采样权重数组, hRow 输出有符号int16行, outN 输出像素数
func simdResampleHorizCubicI16(sRow []byte, taps []horizCubicTap, hRow [][4]int16, outN int) {
	if outN <= 0 {
		return
	}
	if !simdHasAVX2 || outN < 2 {
		simdResampleHorizCubicI16Generic(sRow, taps, hRow, outN)
		return
	}
	_ = taps[outN-1]
	_ = hRow[outN-1]
	vec := outN &^ 1
	resampleHorizCubicI16AVX2(&sRow[0], &taps[0], &hRow[0], vec)
	if vec < outN {
		simdResampleHorizCubicI16Generic(sRow, taps[vec:], hRow[vec:], outN-vec)
	}
}

// simdWriteVertCubicI16Row 优先通过AVX2内核执行双三次有符号定点垂直卷积输出
// 入参: dRow 目标RGBA8行, tapRows 4行有符号int16采样行, tapW 4个14位定点垂直权重, outW 输出宽度, forceOpaque 是否强制不透明
func simdWriteVertCubicI16Row(dRow []byte, tapRows [4][][4]int16, tapW [4]int32, outW int, forceOpaque bool) {
	if outW <= 0 {
		return
	}
	if !simdHasAVX2 || outW < 4 {
		simdWriteVertCubicI16RowGeneric(dRow, tapRows, tapW, outW, forceOpaque)
		return
	}
	_ = dRow[outW*4-1]
	_ = tapRows[0][outW-1]
	_ = tapRows[1][outW-1]
	_ = tapRows[2][outW-1]
	_ = tapRows[3][outW-1]
	var opFlag uint32
	if forceOpaque {
		opFlag = 1
	}
	vec := outW &^ 3
	writeVertCubicI16RowAVX2(&dRow[0], &tapRows[0][0], &tapRows[1][0], &tapRows[2][0], &tapRows[3][0], &tapW[0], vec, opFlag)
	if vec < outW {
		tailRows := [4][][4]int16{tapRows[0][vec:], tapRows[1][vec:], tapRows[2][vec:], tapRows[3][vec:]}
		simdWriteVertCubicI16RowGeneric(dRow[vec*4:], tailRows, tapW, outW-vec, forceOpaque)
	}
}

// simdWriteAlphaMaskFill 优先通过AVX2 32B内核填充Alpha8掩码跨度
// 入参: dst 目标掩码跨度切片, cov 覆盖率
func simdWriteAlphaMaskFill(dst []byte, cov uint8) {
	n := len(dst)
	if n == 0 {
		return
	}
	if !simdHasAVX2 || n < 32 {
		simdWriteAlphaMaskFillGeneric(dst, cov)
		return
	}
	vec := n &^ 31
	writeAlphaMaskFillAVX2(&dst[0], vec, uint32(cov))
	if vec < n {
		simdWriteAlphaMaskFillGeneric(dst[vec:], cov)
	}
}

// simdWriteAlphaMaskMul 优先通过AVX2 16B内核将前序Alpha8掩码按精确div255乘以cov写出
// 入参: dst 目标掩码跨度, prev 前序掩码跨度, cov 覆盖率
func simdWriteAlphaMaskMul(dst, prev []byte, cov uint8) {
	n := len(dst)
	if n == 0 {
		return
	}
	if !simdHasAVX2 || n < 16 {
		simdWriteAlphaMaskMulGeneric(dst, prev, cov)
		return
	}
	_ = prev[n-1]
	vec := n &^ 15
	writeAlphaMaskMulAVX2(&dst[0], &prev[0], vec, uint32(cov))
	if vec < n {
		simdWriteAlphaMaskMulGeneric(dst[vec:], prev[vec:], cov)
	}
}

// simdFillRadialGradSpanOpaque 优先通过AVX2 4路双精度VSQRTPD内核填充同心圆径向渐变Span
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, rx/ry 初始相对中心坐标, m0/m3 X步进增量, scale LUT缩放系数, r1Sq 半径平方, count 像素数
func simdFillRadialGradSpanOpaque(dst []byte, lut *[1024]uint32, rx, ry, m0, m3, scale, r1Sq float64, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 4 {
		simdFillRadialGradSpanOpaqueGeneric(dst, lut, rx, ry, m0, m3, scale, r1Sq, count)
		return
	}
	_ = dst[count*4-1]
	vec := count &^ 3
	fillRadialGradSpanOpaqueAVX2(&dst[0], &lut[0], rx, ry, m0, m3, scale, r1Sq, vec)
	if vec < count {
		fv := float64(vec)
		simdFillRadialGradSpanOpaqueGeneric(dst[vec*4:], lut, rx+fv*m0, ry+fv*m3, m0, m3, scale, r1Sq, count-vec)
	}
}

// simdJPEGMCU420YCCKToCMYK 优先通过AVX2内核将16x16 4:2:0:4 YCCK MCU直出标准CMYK像素块
// 入参: dst 目标MCU左上角起始切片, stride 行跨度, yBlk 四个8x8亮度块, cbBlk/crBlk 8x8色度块, kBlk 四个8x8黑版块
func simdJPEGMCU420YCCKToCMYK(dst []byte, stride int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8, kBlk *[4][64]uint8) {
	if !simdHasAVX2 {
		simdJPEGMCU420YCCKToCMYKGeneric(dst, stride, yBlk, cbBlk, crBlk, kBlk)
		return
	}
	_ = dst[15*stride+63]
	jpegMCU420YCCKToCMYKAVX2(&dst[0], stride, &yBlk[0][0], &cbBlk[0], &crBlk[0], &kBlk[0][0])
}

// simdUnpackRGB24ToRGBA8 优先通过AVX2内核将RGB24扫描线展开为不透明RGBA8行
// 入参: dst 目标RGBA8切片, src 源RGB24切片, count 像素数
func simdUnpackRGB24ToRGBA8(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 10 {
		simdUnpackRGB24ToRGBA8Generic(dst, src, count)
		return
	}
	_ = dst[count*4-1]
	_ = src[count*3-1]
	vec := (count - 2) &^ 7
	unpackRGB24ToRGBA8AVX2(&dst[0], &src[0], vec)
	if vec < count {
		simdUnpackRGB24ToRGBA8Generic(dst[vec*4:], src[vec*3:], count-vec)
	}
}

// simdPremulNRGBA8Row 优先通过AVX2内核对非预乘NRGBA8行执行精确div255预乘并返回是否全不透明
// 入参: dst 目标预乘RGBA8行, src 源非预乘NRGBA8行, count 像素数
// 返回: bool 本行是否全不透明
func simdPremulNRGBA8Row(dst, src []byte, count int) bool {
	if count <= 0 {
		return true
	}
	if !simdHasAVX2 || count < 8 {
		return simdPremulNRGBA8RowGeneric(dst, src, count)
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	vec := count &^ 7
	opaque := premulNRGBA8RowAVX2(&dst[0], &src[0], vec)
	if vec < count {
		if !simdPremulNRGBA8RowGeneric(dst[vec*4:], src[vec*4:], count-vec) {
			opaque = false
		}
	}
	return opaque
}

// simdBoxBlurVStep 优先通过AVX2内核执行垂直盒滤均值写出与累加器融合更新
// 入参: dst 输出行, addRow 入窗行, subRow 出窗行, acc 累加器, half 舍入偏置, mul32 32-bit定点倒数乘子
func simdBoxBlurVStep(dst, addRow, subRow []byte, acc []uint32, half, mul32 uint32) {
	n := len(dst)
	if n == 0 {
		return
	}
	if !simdHasAVX2 || n < 8 {
		simdBoxBlurVStepGeneric(dst, addRow, subRow, acc, half, mul32)
		return
	}
	_ = addRow[n-1]
	_ = subRow[n-1]
	_ = acc[n-1]
	vec := n &^ 7
	boxBlurVStepAVX2(&dst[0], &addRow[0], &subRow[0], &acc[0], vec, half, mul32)
	if vec < n {
		simdBoxBlurVStepGeneric(dst[vec:], addRow[vec:], subRow[vec:], acc[vec:], half, mul32)
	}
}

// simdBoxBlurVWrite 优先通过AVX2内核执行垂直盒滤均值写出输出
// 入参: dst 输出行, acc 累加器, half 舍入偏置, mul32 32-bit定点倒数乘子
func simdBoxBlurVWrite(dst []byte, acc []uint32, half, mul32 uint32) {
	n := len(dst)
	if n == 0 {
		return
	}
	if !simdHasAVX2 || n < 8 {
		simdBoxBlurVWriteGeneric(dst, acc, half, mul32)
		return
	}
	_ = acc[n-1]
	vec := n &^ 7
	boxBlurVWriteAVX2(&dst[0], &acc[0], vec, half, mul32)
	if vec < n {
		simdBoxBlurVWriteGeneric(dst[vec:], acc[vec:], half, mul32)
	}
}

// simdBoxBlurVAccAdd 优先通过AVX2内核将字节行累加至32-bit垂直盒滤累加器
// 入参: acc 累加器, row 字节行
func simdBoxBlurVAccAdd(acc []uint32, row []byte) {
	n := len(row)
	if n == 0 {
		return
	}
	if !simdHasAVX2 || n < 8 {
		simdBoxBlurVAccAddGeneric(acc, row)
		return
	}
	_ = acc[n-1]
	vec := n &^ 7
	boxBlurVAccAddAVX2(&acc[0], &row[0], vec)
	if vec < n {
		simdBoxBlurVAccAddGeneric(acc[vec:], row[vec:])
	}
}

// simdBoxBlurVAccSub 优先通过AVX2内核从32-bit垂直盒滤累加器减去字节行
// 入参: acc 累加器, row 字节行
func simdBoxBlurVAccSub(acc []uint32, row []byte) {
	n := len(row)
	if n == 0 {
		return
	}
	if !simdHasAVX2 || n < 8 {
		simdBoxBlurVAccSubGeneric(acc, row)
		return
	}
	_ = acc[n-1]
	vec := n &^ 7
	boxBlurVAccSubAVX2(&acc[0], &row[0], vec)
	if vec < n {
		simdBoxBlurVAccSubGeneric(acc[vec:], row[vec:])
	}
}

// simdBoxBlurHRGBASpan 优先通过AVX2 4通道并行内核执行RGBA8水平盒滤单段滑窗
// 入参: dst 输出切片, addSrc 入窗切片, subSrc 出窗切片, acc 四通道累加器, count 像素数, addStep/subStep 步长, half 偏置, mul32 乘子
func simdBoxBlurHRGBASpan(dst, addSrc, subSrc []byte, acc *[4]uint32, count, addStep, subStep int, half, mul32 uint32) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 {
		simdBoxBlurHRGBASpanGeneric(dst, addSrc, subSrc, acc, count, addStep, subStep, half, mul32)
		return
	}
	_ = dst[count*4-1]
	if addStep > 0 {
		_ = addSrc[(count-1)*addStep+3]
	} else {
		_ = addSrc[3]
	}
	if subStep > 0 {
		_ = subSrc[(count-1)*subStep+3]
	} else {
		_ = subSrc[3]
	}
	boxBlurHRGBASpanAVX2(&dst[0], &addSrc[0], &subSrc[0], acc, count, addStep, subStep, half, mul32)
}

// simdBoxBlurHAlpha4Rows 优先通过AVX2 4行并行内核执行Alpha8水平盒滤滑窗
// 入参: d0..d3 输出4行, a0..a3 入窗4行, s0..s3 出窗4行, sums 4行累加器, count 像素数, addMode/subMode 是否加减, half 偏置, mul32 乘子
func simdBoxBlurHAlpha4Rows(d0, d1, d2, d3, a0, a1, a2, a3, s0, s1, s2, s3 []byte, sums *[4]uint32, count, addMode, subMode int, half, mul32 uint32) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 {
		simdBoxBlurHAlpha4RowsGeneric(d0, d1, d2, d3, a0, a1, a2, a3, s0, s1, s2, s3, sums, count, addMode, subMode, half, mul32)
		return
	}
	_ = d0[count-1]
	_ = d1[count-1]
	_ = d2[count-1]
	_ = d3[count-1]
	var args boxBlurHAlpha4Args
	args.dst = [4]*byte{&d0[0], &d1[0], &d2[0], &d3[0]}
	if addMode != 0 {
		_ = a0[count-1]
		_ = a1[count-1]
		_ = a2[count-1]
		_ = a3[count-1]
		args.add = [4]*byte{&a0[0], &a1[0], &a2[0], &a3[0]}
	}
	if subMode != 0 {
		_ = s0[count-1]
		_ = s1[count-1]
		_ = s2[count-1]
		_ = s3[count-1]
		args.sub = [4]*byte{&s0[0], &s1[0], &s2[0], &s3[0]}
	}
	args.sums = *sums
	args.count = count
	args.addStep = addMode
	args.subStep = subMode
	args.half = half
	args.mul32 = mul32
	boxBlurHAlpha4RowsAVX2(&args)
	*sums = args.sums
}

// simdExtractAlphaRGBA8 优先通过AVX2内核提取RGBA8行单通道Alpha8
// 入参: dst 目标Alpha8行, src 源RGBA8行, count 像素数
func simdExtractAlphaRGBA8(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 16 {
		simdExtractAlphaRGBA8Generic(dst, src, count)
		return
	}
	_ = dst[count-1]
	_ = src[count*4-1]
	vec := count &^ 15
	extractAlphaRGBA8AVX2(&dst[0], &src[0], vec)
	if vec < count {
		simdExtractAlphaRGBA8Generic(dst[vec:], src[vec*4:], count-vec)
	}
}

// simdExtractBilinearAlphaRGBA8 优先通过AVX2内核执行双行双线性Alpha提取
// 入参: dst 目标Alpha8行, r0 上行, r1 下行, count 像素数, w00/w10/w01/w11 权重
func simdExtractBilinearAlphaRGBA8(dst, r0, r1 []byte, count int, w00, w10, w01, w11 uint32) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdExtractBilinearAlphaRGBA8Generic(dst, r0, r1, count, w00, w10, w01, w11)
		return
	}
	_ = dst[count-1]
	_ = r0[(count+1)*4-1]
	_ = r1[(count+1)*4-1]
	vec := count &^ 7
	extractBilinearAlphaRGBA8AVX2(&dst[0], &r0[0], &r1[0], vec, w00, w10, w01, w11)
	if vec < count {
		simdExtractBilinearAlphaRGBA8Generic(dst[vec:], r0[vec*4:], r1[vec*4:], count-vec, w00, w10, w01, w11)
	}
}

// simdComposeShadowOverRGBA8 优先通过AVX2内核将阴影LUT与源RGBA8行按SrcOver合成
// 入参: dst 目标行, src 源行, mask 模糊Alpha行, lut 预乘查找表, count 像素数
func simdComposeShadowOverRGBA8(dst, src, mask []byte, lut *[256]uint32, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdComposeShadowOverRGBA8Generic(dst, src, mask, lut, count)
		return
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	_ = mask[count-1]
	vec := count &^ 7
	composeShadowOverRGBA8AVX2(&dst[0], &src[0], &mask[0], &lut[0], vec)
	if vec < count {
		simdComposeShadowOverRGBA8Generic(dst[vec*4:], src[vec*4:], mask[vec:], lut, count-vec)
	}
}

// simdComposeInnerShadowRGBA8 优先通过AVX2 8像素内核将反相模糊后的内阴影LUT与源RGBA8行按SrcAtop合成
// 入参: dst 目标行, src 源行, blurAlpha 模糊后源Alpha行, lut 预乘查找表, count 像素数
func simdComposeInnerShadowRGBA8(dst, src, blurAlpha []byte, lut *[256]uint32, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdComposeInnerShadowRGBA8Generic(dst, src, blurAlpha, lut, count)
		return
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	_ = blurAlpha[count-1]
	vec := count &^ 7
	composeInnerShadowRGBA8AVX2(&dst[0], &src[0], &blurAlpha[0], &lut[0], vec)
	if vec < count {
		simdComposeInnerShadowRGBA8Generic(dst[vec*4:], src[vec*4:], blurAlpha[vec:], lut, count-vec)
	}
}

// simdColorMatrixRGBA8Row 优先通过AVX2 4路双精度内核逐像素执行5x4色彩矩阵变换
// 入参: dst 目标行, src 源行, count 像素数, km 预打包列向量矩阵, invAlpha Alpha倒数表
func simdColorMatrixRGBA8Row(dst, src []byte, count int, km *colorMatrixKernel, invAlpha *[256]float64) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 {
		simdColorMatrixRGBA8RowGeneric(dst, src, count, km, invAlpha)
		return
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	colorMatrixRGBA8RowAVX2(&dst[0], &src[0], count, km, &invAlpha[0])
}

// simdWriteVertFixedGray8Row 优先通过AVX2内核执行Gray8定点垂直卷积并输出单字节灰度行
// 入参: dRow 目标Gray8行, tapRows 水平重采样后的16位定点行列表, tapW 14位定点垂直权重, nTaps 垂直tap数, outW 输出宽度
func simdWriteVertFixedGray8Row(dRow []byte, tapRows [][][4]uint16, tapW []uint32, nTaps, outW int) {
	if outW <= 0 || nTaps <= 0 {
		return
	}
	if !simdHasAVX2 || outW < 8 {
		simdWriteVertFixedGray8RowGeneric(dRow, tapRows, tapW, nTaps, outW)
		return
	}
	_ = dRow[outW-1]
	vec := outW &^ 7
	if nTaps == 2 {
		_ = tapRows[0][outW-1]
		_ = tapRows[1][outW-1]
		writeVertFixedGray8Row2AVX2(&dRow[0], &tapRows[0][0], &tapRows[1][0], tapW[0], tapW[1], vec)
	} else if nTaps <= 64 {
		var ptrs [64]*[4]uint16
		for k := range nTaps {
			_ = tapRows[k][outW-1]
			ptrs[k] = &tapRows[k][0]
		}
		writeVertFixedGray8RowNAVX2(&dRow[0], &ptrs[0], &tapW[0], nTaps, vec)
	} else {
		simdWriteVertFixedGray8RowGeneric(dRow, tapRows, tapW, nTaps, outW)
		return
	}
	if vec < outW {
		var tailBuf [64][][4]uint16
		tail := tailBuf[:nTaps]
		for k := range nTaps {
			tail[k] = tapRows[k][vec:]
		}
		simdWriteVertFixedGray8RowGeneric(dRow[vec:], tail, tapW, nTaps, outW-vec)
	}
}

// simdSampleAffineBilinearRGBA8 优先通过AVX2 2像素内核执行16.16定点仿射双线性RGBA8采样
// 入参: dst 目标RGBA8起始切片, src 源像素字节切片, srcStride 源行跨度, uFix/vFix 初始16.16坐标, duFix/dvFix X步进增量, count 像素数, forceOpaque 是否强制不透明
func simdSampleAffineBilinearRGBA8(dst, src []byte, srcStride int, uFix, vFix, duFix, dvFix int64, count int, forceOpaque bool) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 2 {
		simdSampleAffineBilinearRGBA8Generic(dst, src, srcStride, uFix, vFix, duFix, dvFix, count, forceOpaque)
		return
	}
	_ = dst[count*4-1]
	var opFlag uint32
	if forceOpaque {
		opFlag = 1
	}
	vec := count &^ 1
	sampleAffineBilinearRGBA8AVX2(&dst[0], &src[0], srcStride, uFix, vFix, duFix, dvFix, vec, opFlag)
	if vec < count {
		simdSampleAffineBilinearRGBA8Generic(dst[vec*4:], src, srcStride, uFix+int64(vec)*duFix, vFix+int64(vec)*dvFix, duFix, dvFix, count-vec, forceOpaque)
	}
}

// simdFillTwoCircleRadialGradSpan 优先通过AVX2 4路双精度VSQRTPD内核填充双圆径向渐变SpreadPad扫描行
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, p 双圆渐变预计算参数, lx/ly 初始局部坐标, count 像素数
func simdFillTwoCircleRadialGradSpan(dst []byte, lut *[1024]uint32, p *twoCircleRadialSpanParams, lx, ly float64, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 4 || (p.a != 0 && !((p.a >= 1e-290 && p.a <= 1e290) || (p.a <= -1e-290 && p.a >= -1e290))) {
		simdFillTwoCircleRadialGradSpanGeneric(dst, lut, p, lx, ly, count)
		return
	}
	_ = dst[count*4-1]
	vec := count &^ 3
	fillTwoCircleRadialGradSpanAVX2(&dst[0], &lut[0], p, lx, ly, vec)
	if vec < count {
		fv := float64(vec)
		simdFillTwoCircleRadialGradSpanGeneric(dst[vec*4:], lut, p, lx+fv*p.m0, ly+fv*p.m3, count-vec)
	}
}

// simdCMYKToRGBA8Row 优先通过AVX2 8像素无除法内核将CMYK像素行精确转换为不透明RGBA8行
// 入参: dst 目标RGBA8行切片, src 源CMYK行切片, count 像素数
func simdCMYKToRGBA8Row(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	if !simdHasAVX2 || count < 8 {
		simdCMYKToRGBA8RowGeneric(dst, src, count)
		return
	}
	_ = dst[count*4-1]
	_ = src[count*4-1]
	vec := count &^ 7
	cmykToRGBA8RowAVX2(&dst[0], &src[0], vec)
	if vec < count {
		simdCMYKToRGBA8RowGeneric(dst[vec*4:], src[vec*4:], count-vec)
	}
}

// simdMipmapOddXRGBA8 优先通过AVX2定点倒数乘子内核执行奇数宽RGBA8水平降采
// 入参: dst 目标RGBA8行, src 源RGBA8行, srcW 源宽(2*dstW+1), dstW 目标宽
func simdMipmapOddXRGBA8(dst, src []byte, srcW, dstW int) {
	if dstW <= 0 {
		return
	}
	den := uint32(srcW)
	if !simdHasAVX2 || dstW < 2 || den > 4096 {
		simdMipmapOddXRGBA8Generic(dst, src, srcW, dstW)
		return
	}
	_ = dst[dstW*4-1]
	_ = src[srcW*4-1]
	half := den >> 1
	mul32 := uint32(((uint64(1) << 32) + uint64(den) - 1) / uint64(den))
	mipmapOddXRGBA8AVX2(&dst[0], &src[0], dstW, half, mul32)
	if dstW&1 != 0 {
		j := dstW - 1
		w0 := uint32(1)
		w1 := uint32(dstW)
		w2 := uint32(dstW)
		so := j * 8
		do := j * 4
		mul := uint64(mul32)
		dst[do] = uint8((uint64(uint32(src[so])*w0+uint32(src[so+4])*w1+uint32(src[so+8])*w2+half) * mul) >> 32)
		dst[do+1] = uint8((uint64(uint32(src[so+1])*w0+uint32(src[so+5])*w1+uint32(src[so+9])*w2+half) * mul) >> 32)
		dst[do+2] = uint8((uint64(uint32(src[so+2])*w0+uint32(src[so+6])*w1+uint32(src[so+10])*w2+half) * mul) >> 32)
		dst[do+3] = uint8((uint64(uint32(src[so+3])*w0+uint32(src[so+7])*w1+uint32(src[so+11])*w2+half) * mul) >> 32)
	}
}

// simdMipmapOddYRGBA8 优先通过AVX2定点倒数乘子内核执行奇数高三行RGBA8垂直降采
// 入参: dst 目标行, r0/r1/r2 连续三行源数据, dstW 像素宽, w0/w1/w2 权重, den 总权重分母
func simdMipmapOddYRGBA8(dst, r0, r1, r2 []byte, dstW int, w0, w1, w2, den uint32) {
	if dstW <= 0 {
		return
	}
	if !simdHasAVX2 || dstW < 4 || den > 4096 {
		simdMipmapOddYRGBA8Generic(dst, r0, r1, r2, dstW, w0, w1, w2, den)
		return
	}
	n := dstW * 4
	_ = dst[n-1]
	_ = r0[n-1]
	_ = r1[n-1]
	_ = r2[n-1]
	half := den >> 1
	mul32 := uint32(((uint64(1) << 32) + uint64(den) - 1) / uint64(den))
	vecB := n &^ 15
	mipmapOddYRGBA8AVX2(&dst[0], &r0[0], &r1[0], &r2[0], vecB, w0, w1, w2, half, mul32)
	if vecB < n {
		simdMipmapOddYRGBA8Generic(dst[vecB:], r0[vecB:], r1[vecB:], r2[vecB:], (n-vecB)>>2, w0, w1, w2, den)
	}
}
