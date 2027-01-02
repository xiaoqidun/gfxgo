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

//go:build (!amd64 && !arm64) || purego

package gfxgo

// simdAdler32Update 调度纯Go回退Adler-32增量更新
// 入参: adler 当前校验和, p 待累加字节切片
// 返回: uint32 更新后校验和
func simdAdler32Update(adler uint32, p []byte) uint32 {
	return simdAdler32UpdateGeneric(adler, p)
}

// simdPackRGBAtoRGB24 调度纯Go回退RGBA到RGB24打包
// 入参: dst 输出RGB24切片, src 源RGBA切片, count 像素数
func simdPackRGBAtoRGB24(dst, src []byte, count int) {
	simdPackRGBAtoRGB24Generic(dst, src, count)
}

// simdPackRGBAtoGray8 调度纯Go回退RGBA到Gray8打包
// 入参: dst 输出Gray8切片, src 源RGBA切片, count 像素数
func simdPackRGBAtoGray8(dst, src []byte, count int) {
	simdPackRGBAtoGray8Generic(dst, src, count)
}

// simdUnpackGray8ToRGBA8 调度纯Go回退Gray8到不透明RGBA8行展开
// 入参: dst 目标RGBA8切片, src 源Gray8切片, count 像素数
func simdUnpackGray8ToRGBA8(dst, src []byte, count int) {
	simdUnpackGray8ToRGBA8Generic(dst, src, count)
}

// simdFlateDecodeHuffFast 在非amd64/arm64平台返回false回退纯Go无分支64-bit解压热循环
// 入参: st 解压状态
// 返回: bool 恒为false
func simdFlateDecodeHuffFast(_ *flateDecodeFastState) bool {
	return false
}

// simdFlateSlideHash 调度纯Go回退16位DEFLATE哈希表饱和滑窗
// 入参: tbl 待滑移哈希表切片, shift 滑窗字节数
func simdFlateSlideHash(tbl []uint16, shift uint16) {
	simdFlateSlideHashGeneric(tbl, shift)
}

// simdFlateFastScan 在非amd64平台返回false回退纯Go快速LZ77扫描
// 入参: st 扫描状态
// 返回: bool 恒为false
func simdFlateFastScan(_ *flateFastScanState) bool {
	return false
}

// simdFlateBucket4Scan 在非amd64平台返回false回退纯Go 4路桶LZ77扫描
// 入参: st 扫描状态
// 返回: bool 恒为false
func simdFlateBucket4Scan(_ *flateBucket4ScanState) bool {
	return false
}

// simdFlateChainScan 在非amd64/arm64平台返回false回退纯Go主链LZ77扫描
// 入参: st 扫描状态
// 返回: bool 恒为false
func simdFlateChainScan(_ *flateChainScanState) bool {
	return false
}

// simdPNGRowNoneSAD 调度纯Go回退None滤波行带剪枝SAD计算
// 入参: cur 当前行字节切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGRowNoneSAD(cur []byte, limit uint32) uint32 {
	return simdPNGRowNoneSADGeneric(cur, limit)
}

// simdPNGFilterSubUpSAD 调度纯Go回退Sub/Up差分滤波与剪枝SAD计算
// 入参: dst 输出差分切片, cur 当前切片, ref 参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGFilterSubUpSAD(dst, cur, ref []byte, limit uint32) uint32 {
	return simdPNGFilterSubUpSADGeneric(dst, cur, ref, limit)
}

// simdPNGFilterAvgFirstSAD 调度纯Go回退首行Average滤波与剪枝SAD计算
// 入参: dst 输出差分切片, cur 当前切片, left 左参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGFilterAvgFirstSAD(dst, cur, left []byte, limit uint32) uint32 {
	return simdPNGFilterAvgFirstSADGeneric(dst, cur, left, limit)
}

// simdPNGFilterAvgSAD 调度纯Go回退Average滤波与剪枝SAD计算
// 入参: dst 输出差分切片, cur 当前切片, left 左参考切片, up 上参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGFilterAvgSAD(dst, cur, left, up []byte, limit uint32) uint32 {
	return simdPNGFilterAvgSADGeneric(dst, cur, left, up, limit)
}

// simdPNGFilterPaethSAD 调度纯Go回退Paeth滤波与剪枝SAD计算
// 入参: dst 输出差分切片, cur 当前切片, left 左参考切片, up 上参考切片, upLeft 左上参考切片, limit 剪枝阈值
// 返回: uint32 累计SAD
func simdPNGFilterPaethSAD(dst, cur, left, up, upLeft []byte, limit uint32) uint32 {
	return simdPNGFilterPaethSADGeneric(dst, cur, left, up, upLeft, limit)
}

// simdFillSolid32 调度纯Go回退32位纯色填充
// 入参: dst 目标字节切片, px 32位像素, count 像素数
func simdFillSolid32(dst []byte, px uint32, count int) {
	simdFillSolid32Generic(dst, px, count)
}

// simdBlendSolidSpan 调度纯Go回退纯色半透明SrcOver合成
// 入参: dst 目标行切片, sr/sg/sb/sa 预乘颜色通道, count 像素数
func simdBlendSolidSpan(dst []byte, sr, sg, sb, sa uint8, count int) {
	simdBlendSolidSpanGeneric(dst, sr, sg, sb, sa, count)
}

// simdBlitGlyphRectSolid 调度纯Go回退不透明纯色字形2D矩形合成
// 入参: dst 目标矩形左上角切片, dstStride 目标行字节跨度, alpha 源矩形左上角切片, alphaStride 源行字节跨度, r/g/b 源颜色, w 宽度, h 高度, dstOpaque 目标表面是否全不透明
func simdBlitGlyphRectSolid(dst []byte, dstStride int, alpha []byte, alphaStride int, r, g, b uint8, w, h int, dstOpaque bool) {
	simdBlitGlyphRectSolidGeneric(dst, dstStride, alpha, alphaStride, r, g, b, w, h, dstOpaque)
}

// simdBlitGlyphRectAlpha 调度纯Go回退半透明预乘纯色字形2D矩形SrcOver合成
// 入参: dst 目标矩形左上角切片, dstStride 目标行字节跨度, alpha 源矩形左上角切片, alphaStride 源行字节跨度, sr/sg/sb/sa 源预乘RGBA, w 宽度, h 高度
func simdBlitGlyphRectAlpha(dst []byte, dstStride int, alpha []byte, alphaStride int, sr, sg, sb, sa uint8, w, h int) {
	simdBlitGlyphRectAlphaGeneric(dst, dstStride, alpha, alphaStride, sr, sg, sb, sa, w, h)
}

// simdBlitGlyphRunSolid 调度纯Go回退不透明纯色字形批贴图
// 入参: items 待贴图字形项切片, dstStride 目标行字节跨度, r/g/b 源不透明RGB, dstOpaque 目标表面是否全不透明
func simdBlitGlyphRunSolid(items []glyphBlitItem, dstStride int, r, g, b uint8, dstOpaque bool) {
	simdBlitGlyphRunSolidGeneric(items, dstStride, r, g, b, dstOpaque)
}

// simdBlendPremulRow 调度纯Go回退预乘RGBA8行SrcOver合成
// 入参: dst 目标行, src 源行, count 像素数, opByte 透明度字节
func simdBlendPremulRow(dst, src []byte, count int, opByte uint32) {
	simdBlendPremulRowGeneric(dst, src, count, opByte)
}

// simdResampleHorizBilinearU16 调度纯Go回退12B紧凑水平双线性14位定点卷积
// 入参: sRow 源RGBA8行, taps 12B紧凑采样权重数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizBilinearU16(sRow []byte, taps []horizBilinearTap, hRow [][4]uint16, outN int) {
	simdResampleHorizBilinearU16Generic(sRow, taps, hRow, outN)
}

// simdWriteVertFixedRow 调度纯Go回退垂直14位定点卷积输出
// 入参: dRow 目标RGBA8行, tapRows 垂直采样行数组, tapW 权重数组, nTaps 采样行数, outW 输出宽度, forceOpaque 是否强制不透明
func simdWriteVertFixedRow(dRow []byte, tapRows [][][4]uint16, tapW []uint32, nTaps, outW int, forceOpaque bool) {
	simdWriteVertFixedRowGeneric(dRow, tapRows, tapW, nTaps, outW, forceOpaque)
}

// simdExtractRGBAMCU420Opaque 调度纯Go回退16x16不透明RGBA到JPEG 4:2:0宏块提取
// 入参: pix 宏块左上角首像素切片, stride 行字节跨度, yBlocks/cb/cr 输出块
func simdExtractRGBAMCU420Opaque(pix []byte, stride int, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	simdExtractRGBAMCU420OpaqueGeneric(pix, stride, yBlocks, cb, cr)
}

// simdJPEGFDCTLLM 调度纯Go回退8x8整数LLM FDCT
// 入参: b 8x8像素块指针
func simdJPEGFDCTLLM(b *[64]int32) {
	simdJPEGFDCTLLMGeneric(b)
}

// simdJPEGQuantizeNatural 调度纯Go回退按自然序无除法量化8x8块并产出64-bit非零位图
// 入参: raw 8x8 FDCT系数块, half 自然序半步长表, recip 自然序32位倒数表, dst 自然序int16量化输出
// 返回: uint64 64-bit自然序非零位图
func simdJPEGQuantizeNatural(raw *[64]int32, half *[64]int32, recip *[64]uint32, dst *[64]int16) uint64 {
	return simdJPEGQuantizeNaturalGeneric(raw, half, recip, dst)
}

// simdJPEGFDCTQuantZigZag 调度纯Go回退融合FDCT、无除法量化与ZigZag重排
// 入参: raw 8x8电平平移像素块, qt 量化表, zz ZigZag序量化输出块
// 返回: uint64 64-bit ZigZag序非零位图
func simdJPEGFDCTQuantZigZag(raw *[64]int32, qt *jpegQuantTable, zz *[64]int16) uint64 {
	return simdJPEGFDCTQuantZigZagGeneric(raw, qt, zz)
}

// simdRGBAAllOpaque 调度纯Go回退RGBA行不透明检查
// 入参: row 4字节对齐的RGBA像素行字节切片
// 返回: bool 是否全不透明
func simdRGBAAllOpaque(row []byte) bool {
	return simdRGBAAllOpaqueGeneric(row)
}

// simdYCbCr444RowToRGBA 调度纯Go回退4:4:4/4:4:0行转换至不透明RGBA8行
// 入参: dst 目标RGBA8行, yRow 亮度行, cbRow Cb行, crRow Cr行, count 像素数
func simdYCbCr444RowToRGBA(dst, yRow, cbRow, crRow []byte, count int) {
	simdYCbCr444RowToRGBAGeneric(dst, yRow, cbRow, crRow, count)
}

// simdYCbCr42xRowToRGBA 调度纯Go回退4:2:0/4:2:2单行色度对转换至不透明RGBA8行
// 入参: dst 目标RGBA8行, yRow 亮度行, cbRow Cb行, crRow Cr行, pairs 色度对数
func simdYCbCr42xRowToRGBA(dst, yRow, cbRow, crRow []byte, pairs int) {
	simdYCbCr42xRowToRGBAGeneric(dst, yRow, cbRow, crRow, pairs)
}

// simdYCbCr420DualRowToRGBA 调度纯Go回退4:2:0双行共享色度对转换至两行不透明RGBA8
// 入参: dst0 偶行RGBA8, dst1 奇行RGBA8, yRow0 偶行亮度, yRow1 奇行亮度, cbRow 共享Cb行, crRow 共享Cr行, pairs 色度对数
func simdYCbCr420DualRowToRGBA(dst0, dst1, yRow0, yRow1, cbRow, crRow []byte, pairs int) {
	simdYCbCr420DualRowToRGBAGeneric(dst0, dst1, yRow0, yRow1, cbRow, crRow, pairs)
}

// simdJPEGMCU420ToRGBA 调度纯Go回退转换16x16的4:2:0 MCU至不透明RGBA8像素块
// 入参: dst 目标MCU左上角起始切片, stride 行跨度, yBlk 四个8x8亮度块, cbBlk/crBlk 8x8色度块
func simdJPEGMCU420ToRGBA(dst []byte, stride int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8) {
	simdJPEGMCU420ToRGBAGeneric(dst, stride, yBlk, cbBlk, crBlk)
}

// simdMipmap2x2RGBA8 调度纯Go回退2x2像素平均降采样
// 入参: dst 输出行, r0 偶行, r1 奇行, count 输出像素数
func simdMipmap2x2RGBA8(dst, r0, r1 []byte, count int) {
	simdMipmap2x2RGBA8Generic(dst, r0, r1, count)
}

// simdMipmap2x1RGBA8 调度纯Go回退水平2x1像素平均降采样
// 入参: dst 输出行, src 源行, count 输出像素数
func simdMipmap2x1RGBA8(dst, src []byte, count int) {
	simdMipmap2x1RGBA8Generic(dst, src, count)
}

// simdMipmap1x2RGBA8 调度纯Go回退垂直1x2像素平均降采样
// 入参: dst 输出行, r0 偶行, r1 奇行, count 输出像素数
func simdMipmap1x2RGBA8(dst, r0, r1 []byte, count int) {
	simdMipmap1x2RGBA8Generic(dst, r0, r1, count)
}

// simdResampleHorizMultiU16 调度纯Go回退多tap非负14位定点水平卷积
// 入参: sRow 源RGBA8行, taps 权重数组, tapOff 偏移数组, tapLen 长度数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizMultiU16(sRow []byte, taps []axisTap, tapOff, tapLen []int, hRow [][4]uint16, outN int) {
	simdResampleHorizMultiU16Generic(sRow, taps, tapOff, tapLen, hRow, outN)
}

// simdJPEGIDCTLLM 非amd64/arm64平台直接返回false回退纯Go无截断int64 2D IDCT
// 入参: src 自然序反量化8x8系数, dst 输出8x8字节块
// 返回: bool 恒为false
func simdJPEGIDCTLLM(_ *[64]int32, _ *[64]uint8) bool {
	return false
}

// simdBlendPremulBg16x16 调度纯Go回退16x16预乘RGBA8宏块背景融合
// 入参: dst 目标1024字节缓冲, src 宏块左上角起点切片, stride 源行跨度, bgRGB 打包背景色, white 是否纯白背景
func simdBlendPremulBg16x16(dst, src []byte, stride int, bgRGB uint32, white bool) {
	simdBlendPremulBg16x16Generic(dst, src, stride, bgRGB, white)
}

// simdBlendNRGBABg16x16 调度纯Go回退16x16非预乘NRGBA8宏块背景融合或标准预乘
// 入参: dst 目标1024字节缓冲, src 宏块左上角起点切片, stride 源行跨度, bgRGB 打包背景色, hasBg 是否启用背景色
func simdBlendNRGBABg16x16(dst, src []byte, stride int, bgRGB uint32, hasBg bool) {
	simdBlendNRGBABg16x16Generic(dst, src, stride, bgRGB, hasBg)
}

// simdBlendSolidSpanMode 调度纯Go回退纯色Multiply/Screen/Darken/Lighten无除法行混合
// 入参: dst 目标行起始切片, sr/sg/sb/sa 预乘纯色通道, count 像素数, mode 混合模式
func simdBlendSolidSpanMode(dst []byte, sr, sg, sb, sa uint8, count int, mode BlendMode) {
	simdBlendSolidSpanModeGeneric(dst, sr, sg, sb, sa, count, mode)
}

// simdBlendRowMode 调度纯Go回退支持opByte的12种高频混合模式行合成
// 入参: dst 目标行, src 源行, count 像素数, opByte 透明度缩放[1..255], mode 混合模式
func simdBlendRowMode(dst, src []byte, count int, opByte uint32, mode BlendMode) {
	simdBlendRowModeGeneric(dst, src, count, opByte, mode)
}

// simdFillLinearGradSpanOpaque 调度纯Go回退不透明线性渐变Span填充
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, tf 初始定点位置, dtf 步进增量, count 像素数
func simdFillLinearGradSpanOpaque(dst []byte, lut *[1024]uint32, tf, dtf int32, count int) {
	simdFillLinearGradSpanOpaqueGeneric(dst, lut, tf, dtf, count)
}

// simdFillLinearColorSpanRGBA8 调度纯Go回退线性差分预乘RGBA8 Span写出
// 入参: dst 目标RGBA8起始切片, r0/g0/b0/a0 255缩放起始预乘通道, dr/dg/db/da 单像素增量, count 像素数
func simdFillLinearColorSpanRGBA8(dst []byte, r0, g0, b0, a0, dr, dg, db, da float32, count int) {
	simdFillLinearColorSpanRGBA8Generic(dst, r0, g0, b0, a0, dr, dg, db, da, count)
}

// simdFillLinearGradSpanSpread 调度纯Go回退Repeat/Reflect线性渐变Span填充
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, phase 初始相位, dphase 步进增量, reflect 是否反射, count 像素数
func simdFillLinearGradSpanSpread(dst []byte, lut *[1024]uint32, phase, dphase uint32, reflect bool, count int) {
	simdFillLinearGradSpanSpreadGeneric(dst, lut, phase, dphase, reflect, count)
}

// simdFillRadialGradSpanSpread 调度纯Go回退同心圆Repeat/Reflect径向渐变Span填充
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, rx/ry 初始相对坐标, m0/m3 步进增量, invPeriod 周期倒数, reflect 是否反射, count 像素数
func simdFillRadialGradSpanSpread(dst []byte, lut *[1024]uint32, rx, ry, m0, m3, invPeriod float64, reflect bool, count int) {
	simdFillRadialGradSpanSpreadGeneric(dst, lut, rx, ry, m0, m3, invPeriod, reflect, count)
}

// simdFillSweepGradSpan 调度纯Go回退扫描角渐变Span填充
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, p 扫描角参数, lx/ly 初始相对坐标, count 像素数
func simdFillSweepGradSpan(dst []byte, lut *[1024]uint32, p *sweepGradSpanParams, lx, ly float64, count int) {
	simdFillSweepGradSpanGeneric(dst, lut, p, lx, ly, count)
}

// simdPNGUnfilterUp 调度纯Go回退PNG Up行原地逆滤波
// 入参: cur 当前行切片, prev 上一行切片
func simdPNGUnfilterUp(cur, prev []byte) {
	simdPNGUnfilterUpGeneric(cur, prev)
}

// simdPNGUnfilterSub 调度纯Go回退PNG Sub行原地逆滤波
// 入参: cur 当前行切片, bpp 每像素字节数
func simdPNGUnfilterSub(cur []byte, bpp int) {
	simdPNGUnfilterSubGeneric(cur, bpp)
}

// simdPNGUnfilterAvg 调度纯Go回退PNG Average行原地逆滤波
// 入参: cur 当前行切片, prev 上一行切片, bpp 每像素字节数
func simdPNGUnfilterAvg(cur, prev []byte, bpp int) {
	simdPNGUnfilterAvgGeneric(cur, prev, bpp)
}

// simdPNGUnfilterPaeth 调度纯Go回退无分支算术版PNG Paeth行原地逆滤波
// 入参: cur 当前行切片, prev 上一行切片, bpp 每像素字节数
func simdPNGUnfilterPaeth(cur, prev []byte, bpp int) {
	simdPNGUnfilterPaethGeneric(cur, prev, bpp)
}

// simdFlateMatchLen 调度纯Go回退计算两段切片最长公共前缀长度
// 入参: a 历史起始切片, b 当前起始切片, maxLen 最大比较长度
// 返回: int 公共前缀长度
func simdFlateMatchLen(a, b []byte, maxLen int) int {
	return simdFlateMatchLenGeneric(a, b, maxLen)
}

// simdFlateWriteSeqs 在非amd64/arm64平台回退优化纯Go 256项shortDistPack融合写出
// 入参: st 序列比特流游标与查表状态
// 返回: bool 恒为false
func simdFlateWriteSeqs(_ *flateWriteSeqsState) bool {
	return false
}

// simdResampleHorizGray8BilinearU16 调度纯Go回退Gray8双线性14位定点水平卷积
// 入参: sRow 8位灰度源行, taps 12B紧凑采样权重数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizGray8BilinearU16(sRow []byte, taps []horizBilinearTap, hRow [][4]uint16, outN int) {
	simdResampleHorizGray8BilinearU16Generic(sRow, taps, hRow, outN)
}

// simdResampleHorizGray8MultiU16 调度纯Go回退Gray8多tap非负14位定点水平卷积
// 入参: sRow 8位灰度源行, taps 权重数组, tapOff 偏移数组, tapLen 长度数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizGray8MultiU16(sRow []byte, taps []axisTap, tapOff, tapLen []int, hRow [][4]uint16, outN int) {
	simdResampleHorizGray8MultiU16Generic(sRow, taps, tapOff, tapLen, hRow, outN)
}

// simdResampleHorizCubicI16 调度纯Go回退RGBA8双三次有符号定点水平卷积
// 入参: sRow 源RGBA8行, taps 24B紧凑双三次采样权重数组, hRow 输出有符号int16行, outN 输出像素数
func simdResampleHorizCubicI16(sRow []byte, taps []horizCubicTap, hRow [][4]int16, outN int) {
	simdResampleHorizCubicI16Generic(sRow, taps, hRow, outN)
}

// simdWriteVertCubicI16Row 调度纯Go回退双三次有符号定点垂直卷积输出
// 入参: dRow 目标RGBA8行, tapRows 4行有符号int16采样行, tapW 4个14位定点垂直权重, outW 输出宽度, forceOpaque 是否强制不透明
func simdWriteVertCubicI16Row(dRow []byte, tapRows [4][][4]int16, tapW [4]int32, outW int, forceOpaque bool) {
	simdWriteVertCubicI16RowGeneric(dRow, tapRows, tapW, outW, forceOpaque)
}

// simdWriteAlphaMaskFill 调度纯Go回退Alpha8掩码跨度填充
// 入参: dst 目标掩码跨度切片, cov 覆盖率
func simdWriteAlphaMaskFill(dst []byte, cov uint8) {
	simdWriteAlphaMaskFillGeneric(dst, cov)
}

// simdWriteAlphaMaskMul 调度纯Go回退Alpha8掩码精确div255相乘写出
// 入参: dst 目标掩码跨度, prev 前序掩码跨度, cov 覆盖率
func simdWriteAlphaMaskMul(dst, prev []byte, cov uint8) {
	simdWriteAlphaMaskMulGeneric(dst, prev, cov)
}

// simdFillRadialGradSpanOpaque 调度纯Go回退同心圆径向渐变Span填充
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, rx/ry 初始相对中心坐标, m0/m3 X步进增量, scale LUT缩放系数, r1Sq 半径平方, count 像素数
func simdFillRadialGradSpanOpaque(dst []byte, lut *[1024]uint32, rx, ry, m0, m3, scale, r1Sq float64, count int) {
	simdFillRadialGradSpanOpaqueGeneric(dst, lut, rx, ry, m0, m3, scale, r1Sq, count)
}

// simdJPEGMCU420YCCKToCMYK 调度纯Go回退16x16 4:2:0:4 YCCK MCU至CMYK转换
// 入参: dst 目标MCU左上角起始切片, stride 行跨度, yBlk 四个8x8亮度块, cbBlk/crBlk 8x8色度块, kBlk 四个8x8黑版块
func simdJPEGMCU420YCCKToCMYK(dst []byte, stride int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8, kBlk *[4][64]uint8) {
	simdJPEGMCU420YCCKToCMYKGeneric(dst, stride, yBlk, cbBlk, crBlk, kBlk)
}

// simdUnpackRGB24ToRGBA8 调度纯Go回退RGB24至不透明RGBA8行展开
// 入参: dst 目标RGBA8切片, src 源RGB24切片, count 像素数
func simdUnpackRGB24ToRGBA8(dst, src []byte, count int) {
	simdUnpackRGB24ToRGBA8Generic(dst, src, count)
}

// simdPremulNRGBA8Row 调度纯Go回退非预乘NRGBA8行精确预乘
// 入参: dst 目标预乘RGBA8行, src 源非预乘NRGBA8行, count 像素数
// 返回: bool 本行是否全不透明
func simdPremulNRGBA8Row(dst, src []byte, count int) bool {
	return simdPremulNRGBA8RowGeneric(dst, src, count)
}

// simdBoxBlurVStep 调度纯Go回退垂直盒式模糊均值写出与累加器融合更新
// 入参: dst 输出行, addRow 入窗行, subRow 出窗行, acc 累加器, half 舍入偏置, mul32 32-bit定点倒数乘子
func simdBoxBlurVStep(dst, addRow, subRow []byte, acc []uint32, half, mul32 uint32) {
	simdBoxBlurVStepGeneric(dst, addRow, subRow, acc, half, mul32)
}

// simdBoxBlurVWrite 调度纯Go回退垂直盒式模糊均值写出输出
// 入参: dst 输出行, acc 累加器, half 舍入偏置, mul32 32-bit定点倒数乘子
func simdBoxBlurVWrite(dst []byte, acc []uint32, half, mul32 uint32) {
	simdBoxBlurVWriteGeneric(dst, acc, half, mul32)
}

// simdBoxBlurVAccAdd 调度纯Go回退垂直盒滤累加器加行
// 入参: acc 累加器, row 字节行
func simdBoxBlurVAccAdd(acc []uint32, row []byte) {
	simdBoxBlurVAccAddGeneric(acc, row)
}

// simdBoxBlurVAccSub 调度纯Go回退垂直盒滤累加器减行
// 入参: acc 累加器, row 字节行
func simdBoxBlurVAccSub(acc []uint32, row []byte) {
	simdBoxBlurVAccSubGeneric(acc, row)
}

// simdBoxBlurHRGBASpan 调度纯Go回退RGBA8水平盒滤单段滑窗
// 入参: dst 输出切片, addSrc 入窗切片, subSrc 出窗切片, acc 四通道累加器, count 像素数, addStep/subStep 步长, half 偏置, mul32 乘子
func simdBoxBlurHRGBASpan(dst, addSrc, subSrc []byte, acc *[4]uint32, count, addStep, subStep int, half, mul32 uint32) {
	simdBoxBlurHRGBASpanGeneric(dst, addSrc, subSrc, acc, count, addStep, subStep, half, mul32)
}

// simdBoxBlurHAlpha4Rows 调度纯Go回退4行并行Alpha8水平盒滤滑窗
// 入参: d0..d3 输出4行, a0..a3 入窗4行, s0..s3 出窗4行, sums 4行累加器, count 像素数, addMode/subMode 是否加减, half 偏置, mul32 乘子
func simdBoxBlurHAlpha4Rows(d0, d1, d2, d3, a0, a1, a2, a3, s0, s1, s2, s3 []byte, sums *[4]uint32, count, addMode, subMode int, half, mul32 uint32) {
	simdBoxBlurHAlpha4RowsGeneric(d0, d1, d2, d3, a0, a1, a2, a3, s0, s1, s2, s3, sums, count, addMode, subMode, half, mul32)
}

// simdExtractAlphaRGBA8 调度纯Go回退RGBA8单通道Alpha提取
// 入参: dst 目标Alpha8行, src 源RGBA8行, count 像素数
func simdExtractAlphaRGBA8(dst, src []byte, count int) {
	simdExtractAlphaRGBA8Generic(dst, src, count)
}

// simdExtractBilinearAlphaRGBA8 调度纯Go回退双行双线性Alpha提取
// 入参: dst 目标Alpha8行, r0 上行, r1 下行, count 像素数, w00/w10/w01/w11 权重
func simdExtractBilinearAlphaRGBA8(dst, r0, r1 []byte, count int, w00, w10, w01, w11 uint32) {
	simdExtractBilinearAlphaRGBA8Generic(dst, r0, r1, count, w00, w10, w01, w11)
}

// simdComposeShadowOverRGBA8 调度纯Go回退投影与原图SrcOver合成
// 入参: dst 目标行, src 源行, mask 模糊Alpha行, lut 预乘颜色查找表, count 像素数
func simdComposeShadowOverRGBA8(dst, src, mask []byte, lut *[256]uint32, count int) {
	simdComposeShadowOverRGBA8Generic(dst, src, mask, lut, count)
}

// simdComposeInnerShadowRGBA8 调度纯Go回退内阴影与原图SrcAtop合成
// 入参: dst 目标行, src 源行, blurAlpha 模糊后源Alpha行, lut 预乘颜色查找表, count 像素数
func simdComposeInnerShadowRGBA8(dst, src, blurAlpha []byte, lut *[256]uint32, count int) {
	simdComposeInnerShadowRGBA8Generic(dst, src, blurAlpha, lut, count)
}

// simdColorMatrixRGBA8Row 调度纯Go回退双精度5x4色彩矩阵行变换
// 入参: dst 目标行, src 源行, count 像素数, km 预打包列向量矩阵, invAlpha Alpha倒数表
func simdColorMatrixRGBA8Row(dst, src []byte, count int, km *colorMatrixKernel, invAlpha *[256]float64) {
	simdColorMatrixRGBA8RowGeneric(dst, src, count, km, invAlpha)
}

// simdWriteVertFixedGray8Row 调度纯Go回退Gray8定点垂直卷积输出
// 入参: dRow 目标Gray8行, tapRows 水平重采样后的16位定点行列表, tapW 14位定点垂直权重, nTaps 垂直tap数, outW 输出宽度
func simdWriteVertFixedGray8Row(dRow []byte, tapRows [][][4]uint16, tapW []uint32, nTaps, outW int) {
	simdWriteVertFixedGray8RowGeneric(dRow, tapRows, tapW, nTaps, outW)
}

// simdSampleAffineBilinearRGBA8 调度纯Go回退16.16定点仿射双线性RGBA8采样
// 入参: dst 目标RGBA8起始切片, src 源像素字节切片, srcStride 源行跨度, uFix/vFix 初始16.16坐标, duFix/dvFix X步进增量, count 像素数, forceOpaque 是否强制不透明
func simdSampleAffineBilinearRGBA8(dst, src []byte, srcStride int, uFix, vFix, duFix, dvFix int64, count int, forceOpaque bool) {
	simdSampleAffineBilinearRGBA8Generic(dst, src, srcStride, uFix, vFix, duFix, dvFix, count, forceOpaque)
}

// simdFillTwoCircleRadialGradSpan 调度纯Go回退双圆径向渐变SpreadPad扫描行填充
// 入参: dst 目标RGBA8起始切片, lut 1024级预乘RGBA8查找表, p 双圆渐变预计算参数, lx/ly 初始局部坐标, count 像素数
func simdFillTwoCircleRadialGradSpan(dst []byte, lut *[1024]uint32, p *twoCircleRadialSpanParams, lx, ly float64, count int) {
	simdFillTwoCircleRadialGradSpanGeneric(dst, lut, p, lx, ly, count)
}

// simdCMYKToRGBA8Row 调度纯Go回退CMYK到不透明RGBA8行无除法精确转换
// 入参: dst 目标RGBA8行切片, src 源CMYK行切片, count 像素数
func simdCMYKToRGBA8Row(dst, src []byte, count int) {
	simdCMYKToRGBA8RowGeneric(dst, src, count)
}

// simdMipmapOddXRGBA8 调度纯Go回退奇数宽RGBA8定点倒数水平降采
// 入参: dst 目标RGBA8行, src 源RGBA8行, srcW 源宽(2*dstW+1), dstW 目标宽
func simdMipmapOddXRGBA8(dst, src []byte, srcW, dstW int) {
	simdMipmapOddXRGBA8Generic(dst, src, srcW, dstW)
}

// simdMipmapOddYRGBA8 调度纯Go回退奇数高三行RGBA8定点倒数垂直降采
// 入参: dst 目标行, r0/r1/r2 连续三行源数据, dstW 像素宽, w0/w1/w2 权重, den 总权重分母
func simdMipmapOddYRGBA8(dst, r0, r1, r2 []byte, dstW int, w0, w1, w2, den uint32) {
	simdMipmapOddYRGBA8Generic(dst, r0, r1, r2, dstW, w0, w1, w2, den)
}
