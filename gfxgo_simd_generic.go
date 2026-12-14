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

//go:build !amd64 && !arm64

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

// simdBlitGlyphSolid 调度纯Go回退不透明纯色字形贴图合成
// 入参: dst 目标RGBA8行, alpha 覆盖率行, r/g/b 源颜色, count 像素数, dstOpaque 目标表面是否全不透明
func simdBlitGlyphSolid(dst, alpha []byte, r, g, b uint8, count int, dstOpaque bool) {
	simdBlitGlyphSolidGeneric(dst, alpha, r, g, b, count, dstOpaque)
}

// simdBlendPremulRow 调度纯Go回退预乘RGBA8行SrcOver合成
// 入参: dst 目标行, src 源行, count 像素数, opByte 透明度字节
func simdBlendPremulRow(dst, src []byte, count int, opByte uint32) {
	simdBlendPremulRowGeneric(dst, src, count, opByte)
}

// simdResampleHorizBilinearU16 调度纯Go回退水平双线性14位定点卷积
// 入参: sRow 源RGBA8行, taps 采样权重数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizBilinearU16(sRow []byte, taps []axisTap, hRow [][4]uint16, outN int) {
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

// simdRGBAAllOpaque 调度纯Go回退RGBA行不透明检查
// 入参: row 4字节对齐的RGBA像素行字节切片
// 返回: bool 是否全不透明
func simdRGBAAllOpaque(row []byte) bool {
	return simdRGBAAllOpaqueGeneric(row)
}
