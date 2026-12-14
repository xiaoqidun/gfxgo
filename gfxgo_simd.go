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

import "encoding/binary"

// simdHasAVX2与simdHasNEON标识当前CPU与操作系统是否启用AVX2或NEON纯Go汇编内核
var (
	simdHasAVX2 bool
	simdHasNEON bool
)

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

// simdResampleHorizBilinearU16Generic 以纯Go执行14位定点2-tap双线性水平卷积输出uint16行
// 入参: sRow 源RGBA8行, taps 长度为outN*2的采样权重数组, hRow 输出uint16行, outN 输出像素数
func simdResampleHorizBilinearU16Generic(sRow []byte, taps []axisTap, hRow [][4]uint16, outN int) {
	if outN <= 0 {
		return
	}
	_ = taps[outN*2-1]
	_ = hRow[outN-1]
	for xi := range outN {
		t0, t1 := taps[xi*2], taps[xi*2+1]
		p0 := uint64(binary.LittleEndian.Uint32(sRow[t0.idx*4:]))
		p1 := uint64(binary.LittleEndian.Uint32(sRow[t1.idx*4:]))
		w0, w1 := uint64(t0.wi), uint64(t1.wi)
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
