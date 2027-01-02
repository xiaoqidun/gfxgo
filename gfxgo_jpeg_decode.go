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
	"bytes"
	"context"
	"encoding/binary"
	"image"
	"image/jpeg"
	"io"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
)

// JPEG标记、色彩变换模式、10位Huffman快查表与ITU-T T.81 IEEE 1180定点IDCT常量
const (
	JPEGColorTransformAuto JPEGColorTransform = iota
	JPEGColorTransformNone
	JPEGColorTransformYCbCr
	jpegModeGray         = 0
	jpegModeYCbCr        = 1
	jpegModeRGB          = 2
	jpegModeCMYK         = 3
	jpegModeYCCK         = 4
	jpegMarkerSOI        = 0xD8
	jpegMarkerEOI        = 0xD9
	jpegMarkerSOF0       = 0xC0
	jpegMarkerSOF1       = 0xC1
	jpegMarkerSOF2       = 0xC2
	jpegMarkerDHT        = 0xC4
	jpegMarkerDQT        = 0xDB
	jpegMarkerDRI        = 0xDD
	jpegMarkerSOS        = 0xDA
	jpegMarkerRST0       = 0xD0
	jpegMarkerRST7       = 0xD7
	jpegMarkerAPP0       = 0xE0
	jpegMarkerAPP14      = 0xEE
	jpegMarkerCOM        = 0xFE
	jpegMarkerTEM        = 0x01
	jpegDecLutBits       = 10
	jpegDecLutSize       = 1 << jpegDecLutBits
	jpegDecPipeBatchMCUs = 128
	idctFix0298          = 9786
	idctFix0390          = 12785
	idctFix0541          = 17734
	idctFix0765          = 25080
	idctFix0899          = 29490
	idctFix1175          = 38531
	idctFix1501          = 49195
	idctFix1847          = 60547
	idctFix1961          = 64277
	idctFix2053          = 67277
	idctFix2562          = 83982
	idctFix3072          = 100687
)

// jpegDecWorkPool与jpegDecFramePool复用MCU解块缓冲与帧级解码表以消除解码临时堆分配
var (
	jpegDecFramePool = sync.Pool{
		New: func() any {
			return &jpegDecFrame{}
		},
	}
	jpegDecWorkPool = sync.Pool{
		New: func() any {
			return &jpegDecMCUWork{}
		},
	}
	jpegDecPipeSlotPool = sync.Pool{
		New: func() any {
			return &jpegDecPipeSlot{coeffs: make([][64]int32, 0, jpegDecPipeBatchMCUs*6)}
		},
	}
)

// JPEGColorTransform 定义JPEG色彩变换覆盖策略，零值按文件头JFIF与Adobe APP14规范自动判定
type JPEGColorTransform uint8

// JPEGDecodeOptions 定义纯Go高性能JPEG解码选项，Workers非正时在含DRI复位标记的图像上自动多核并行解码，ColorTransform零值按文件头自动判定
type JPEGDecodeOptions struct {
	Workers        int
	ColorTransform JPEGColorTransform
}

// CMYKImage 保存4通道8-bit CMYK像素缓冲，Data为已完成Adobe反相、与标准库image.CMYK一致的正向8位CMYK像素数据（0表示无油墨、255表示满油墨），池化分配后使用完毕须调用Release归还底层缓冲
type CMYKImage struct {
	Width   int
	Height  int
	Stride  int
	Data    []byte
	pooled  *pooledBuf
	poolGen uint64
}

// jpegDecHuff 保存10位快速查表与11..16位规范慢查表以实现单次查表命中99.5%+符号
type jpegDecHuff struct {
	valid     bool
	lut       [jpegDecLutSize]uint16
	maxCode   [16]int32
	valOffset [16]int32
	vals      [256]uint8
}

// jpegDecComp 描述SOF0与SOS解析后的单分量采样因子与表索引
type jpegDecComp struct {
	id    byte
	h, v  int
	qtIdx int
	dcTab int
	acTab int
}

// jpegDecFrame 复用解析帧头所需的量化表、Huffman解码表与分量元数据
type jpegDecFrame struct {
	width          int
	height         int
	nComp          int
	colorMode      uint8
	comps          [4]jpegDecComp
	qtValid        [4]bool
	qt             [4][64]int32
	dcHuff         [4]jpegDecHuff
	acHuff         [4]jpegDecHuff
	ri             int
	hasJFIF        bool
	hasAdobe       bool
	adobeTransform byte
	scanStart      int
}

// jpegDecMCUWork 复用单个Worker解码MCU所需的系数、IDCT中间态与8x8像素块缓冲
type jpegDecMCUWork struct {
	coeff [64]int32
	ws    [64]int64
	yBlk  [4][64]uint8
	cbBlk [64]uint8
	crBlk [64]uint8
	kBlk  [4][64]uint8
}

// jpegBitReader 实现面向内存切片的64位MSB-first无分支位流与SWAR 0xFF批读取器
type jpegBitReader struct {
	data   []byte
	pos    int
	end    int
	bits   uint64
	nBits  uint
	marker byte
	err    bool
}

// jpegRSTSpan 保存单个DRI复位区间在熵流中的起止偏移
type jpegRSTSpan struct {
	start int
	end   int
}

// jpegDecPipeMCU 保存无DRI流水线单个MCU的坐标与各块系数索引或纯DC值
type jpegDecPipeMCU struct {
	mx       int32
	my       int32
	coeffIdx [10]int32
	dcVal    [10]uint8
	rowNZ    [10]uint8
}

// jpegDecPipeSlot 封装无DRI多核流水线的固定上限可复用环形槽缓冲
type jpegDecPipeSlot struct {
	nMCU   int
	mcus   [jpegDecPipeBatchMCUs]jpegDecPipeMCU
	coeffs [][64]int32
}

// DecodeJPEG 高速解码JPEG字节流为*image.RGBA、*image.Gray、*image.CMYK或标准库image.Image
// 入参: data JPEG原始字节切片, opts 解码选项
// 返回: image.Image 解码结果图像, error 解码错误
func DecodeJPEG(data []byte, opts JPEGDecodeOptions) (image.Image, error) {
	return DecodeJPEGContext(context.Background(), data, opts)
}

// DecodeJPEGContext 高速解码JPEG字节流并响应Context取消，常见8-bit Baseline DCT Gray/YCbCr/RGB/CMYK/YCCK直出SIMD结果，其余平滑回退标准库
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项
// 返回: image.Image 解码结果图像, error 解码或取消错误
func DecodeJPEGContext(ctx context.Context, data []byte, opts JPEGDecodeOptions) (image.Image, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(data) < 4 {
		return nil, ErrInvalid
	}
	frame := acquireJPEGDecFrame()
	ok := parseJPEGBaselineHeader(data, frame, opts.ColorTransform)
	if ok {
		if !jpegBaselineEntropyOK(frame, len(data)) {
			releaseJPEGDecFrame(frame)
			return nil, ErrInvalid
		}
		var img image.Image
		var decOK bool
		var cerr error
		switch frame.colorMode {
		case jpegModeGray:
			if _, _, err := surfaceByteLayout(frame.width, frame.height, PixelGray8); err != nil {
				releaseJPEGDecFrame(frame)
				return nil, ErrInvalid
			}
			gray := image.NewGray(image.Rect(0, 0, frame.width, frame.height))
			decOK, cerr = decodeJPEGBaselinePixels(ctx, data, frame, gray.Pix, gray.Stride, true, opts.Workers)
			if cerr != nil {
				releaseJPEGDecFrame(frame)
				return nil, cerr
			}
			if decOK {
				img = gray
			}
		case jpegModeCMYK, jpegModeYCCK:
			if _, _, err := surfaceByteLayout(frame.width, frame.height, PixelRGBA8Premul); err != nil {
				releaseJPEGDecFrame(frame)
				return nil, ErrInvalid
			}
			cmyk := image.NewCMYK(image.Rect(0, 0, frame.width, frame.height))
			decOK, cerr = decodeJPEGBaselinePixels(ctx, data, frame, cmyk.Pix, cmyk.Stride, false, opts.Workers)
			if cerr != nil {
				releaseJPEGDecFrame(frame)
				return nil, cerr
			}
			if decOK {
				img = cmyk
			}
		default:
			if _, _, err := surfaceByteLayout(frame.width, frame.height, PixelRGBA8Premul); err != nil {
				releaseJPEGDecFrame(frame)
				return nil, ErrInvalid
			}
			rgba := image.NewRGBA(image.Rect(0, 0, frame.width, frame.height))
			decOK, cerr = decodeJPEGBaselinePixels(ctx, data, frame, rgba.Pix, rgba.Stride, false, opts.Workers)
			if cerr != nil {
				releaseJPEGDecFrame(frame)
				return nil, cerr
			}
			if decOK {
				img = rgba
			}
		}
		releaseJPEGDecFrame(frame)
		if decOK {
			return img, nil
		}
	} else {
		releaseJPEGDecFrame(frame)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return decodeJPEGStdlibFallbackChecked(data, opts.ColorTransform, false)
}

// DecodeJPEGCMYK 高速解码4通道CMYK或YCCK JPEG字节流为CMYKImage
// 入参: data JPEG原始字节切片, opts 解码选项
// 返回: *CMYKImage CMYK图像, error 解码错误
func DecodeJPEGCMYK(data []byte, opts JPEGDecodeOptions) (*CMYKImage, error) {
	return DecodeJPEGCMYKContext(context.Background(), data, opts)
}

// DecodeJPEGCMYKContext 高速解码4通道CMYK或YCCK JPEG字节流为CMYKImage并响应Context取消
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项
// 返回: *CMYKImage CMYK图像, error 解码或取消错误
func DecodeJPEGCMYKContext(ctx context.Context, data []byte, opts JPEGDecodeOptions) (*CMYKImage, error) {
	return decodeJPEGCMYKInternal(ctx, data, opts, false)
}

// DecodeJPEGCMYKPooled 高速解码4通道CMYK或YCCK JPEG字节流为可归还池化的CMYKImage
// 入参: data JPEG原始字节切片, opts 解码选项
// 返回: *CMYKImage 池化CMYK图像, error 解码错误
func DecodeJPEGCMYKPooled(data []byte, opts JPEGDecodeOptions) (*CMYKImage, error) {
	return DecodeJPEGCMYKPooledContext(context.Background(), data, opts)
}

// DecodeJPEGCMYKPooledContext 高速解码4通道CMYK或YCCK JPEG字节流并直接输出可归还池化的CMYKImage，使用完毕可调用Release归还
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项
// 返回: *CMYKImage 池化CMYK图像, error 解码或取消错误
func DecodeJPEGCMYKPooledContext(ctx context.Context, data []byte, opts JPEGDecodeOptions) (*CMYKImage, error) {
	return decodeJPEGCMYKInternal(ctx, data, opts, true)
}

// decodeJPEGCMYKInternal 执行4通道CMYK/YCCK JPEG直解至普通或池化CMYKImage的公共实现
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项, pooled 是否从分档缓冲池分配
// 返回: *CMYKImage 解码结果, error 解码或取消错误
func decodeJPEGCMYKInternal(ctx context.Context, data []byte, opts JPEGDecodeOptions, pooled bool) (*CMYKImage, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(data) < 4 {
		return nil, ErrInvalid
	}
	frame := acquireJPEGDecFrame()
	if parseJPEGBaselineHeader(data, frame, opts.ColorTransform) && (frame.colorMode == jpegModeCMYK || frame.colorMode == jpegModeYCCK) {
		if !jpegBaselineEntropyOK(frame, len(data)) {
			releaseJPEGDecFrame(frame)
			return nil, ErrInvalid
		}
		stride, total, err := surfaceByteLayout(frame.width, frame.height, PixelRGBA8Premul)
		if err != nil {
			releaseJPEGDecFrame(frame)
			return nil, err
		}
		var out *CMYKImage
		if pooled {
			buf, pb, gen := globalSurfacePool.get(total)
			out = &CMYKImage{Width: frame.width, Height: frame.height, Stride: stride, Data: buf, pooled: pb, poolGen: gen}
		} else {
			out = &CMYKImage{Width: frame.width, Height: frame.height, Stride: stride, Data: make([]byte, total)}
		}
		decOK, cerr := decodeJPEGBaselinePixels(ctx, data, frame, out.Data, out.Stride, false, opts.Workers)
		releaseJPEGDecFrame(frame)
		if cerr != nil {
			out.Release()
			return nil, cerr
		}
		if decOK {
			return out, nil
		}
		out.Release()
	} else {
		releaseJPEGDecFrame(frame)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	img, err := decodeJPEGStdlibFallbackChecked(data, opts.ColorTransform, true)
	if err != nil {
		return nil, err
	}
	cmyk, ok := img.(*image.CMYK)
	if !ok {
		return nil, ErrInvalid
	}
	b := cmyk.Bounds()
	w, h := b.Dx(), b.Dy()
	if !pooled && b.Min == (image.Point{}) && cmyk.Stride == w*4 && len(cmyk.Pix) >= w*h*4 {
		return &CMYKImage{Width: w, Height: h, Stride: cmyk.Stride, Data: cmyk.Pix[:w*h*4]}, nil
	}
	stride, total, err := surfaceByteLayout(w, h, PixelRGBA8Premul)
	if err != nil {
		return nil, err
	}
	var out *CMYKImage
	if pooled {
		buf, pb, gen := globalSurfacePool.get(total)
		out = &CMYKImage{Width: w, Height: h, Stride: stride, Data: buf, pooled: pb, poolGen: gen}
	} else {
		out = &CMYKImage{Width: w, Height: h, Stride: stride, Data: make([]byte, total)}
	}
	for y := range h {
		srcOff := cmyk.PixOffset(b.Min.X, b.Min.Y+y)
		copy(out.Data[y*out.Stride:y*out.Stride+w*4], cmyk.Pix[srcOff:srcOff+w*4])
	}
	return out, nil
}

// jpegBaselineEntropyOK 按ITU-T T.81 Baseline Huffman每8x8块至少消耗2位(DC>=1bit且AC>=1bit)的理论下界校验熵流长度
// 入参: f 已解析Baseline帧头, dataLen JPEG完整字节流长度
// 返回: bool 剩余熵流是否满足物理可行下界
func jpegBaselineEntropyOK(f *jpegDecFrame, dataLen int) bool {
	if f == nil || f.width <= 0 || f.height <= 0 || f.nComp <= 0 || f.scanStart <= 0 || f.scanStart >= dataLen {
		return false
	}
	mcuW := uint64(f.comps[0].h) * 8
	mcuH := uint64(f.comps[0].v) * 8
	mcuCols := (uint64(f.width) + mcuW - 1) / mcuW
	mcuRows := (uint64(f.height) + mcuH - 1) / mcuH
	var blocksPerMCU uint64
	for i := range f.nComp {
		blocksPerMCU += uint64(f.comps[i].h) * uint64(f.comps[i].v)
	}
	totalBlocks := mcuCols * mcuRows * blocksPerMCU
	minBytes := (totalBlocks + 3) / 4
	return uint64(dataLen-f.scanStart) >= minBytes
}

// jpegProgressiveACFits 按ITU-T T.81 Progressive AC扫描EOB14极限(每15位最多跳过32767块)校验块数与剩余字节数
// 入参: blocks 扫描覆盖的8x8块总数, remBytes 扫描段剩余原始字节数
// 返回: bool 熵流长度是否满足数学可行下界
func jpegProgressiveACFits(blocks, remBytes uint64) bool {
	if remBytes == 0 {
		return false
	}
	if remBytes > math.MaxUint64/8 {
		return true
	}
	remBits := remBytes * 8
	q := remBits / 15
	if q > math.MaxUint64/32767 {
		return true
	}
	maxBlocks := q*32767 + ((uint64(1) << (remBits % 15)) - 1)
	return blocks <= maxBlocks
}

// validateJPEGStreamBounds 在分配整帧缓冲或回退标准库解码前，校验JPEG帧尺寸可寻址布局及ITU-T T.81熵流理论下界
// 入参: data JPEG字节流, transform 色彩变换覆盖选项, colorNeedRGBA 3通道解码结果是否最终分配RGBA8缓冲
// 返回: error 尺寸越界或熵流不足错误
func validateJPEGStreamBounds(data []byte, transform JPEGColorTransform, colorNeedRGBA bool) error {
	n := len(data)
	if n < 4 || data[0] != 0xFF || data[1] != jpegMarkerSOI {
		return ErrInvalid
	}
	pos := 2
	hasSOF := false
	hasUnsupportedSOF := false
	var sofMarker byte
	var w, h, nc int
	var hMax, vMax int
	var comps [4]jpegDecComp
	for pos < n {
		if data[pos] != 0xFF {
			break
		}
		for pos < n && data[pos] == 0xFF {
			pos++
		}
		if pos >= n {
			break
		}
		m := data[pos]
		pos++
		if m == 0x00 || m == jpegMarkerTEM || (m >= jpegMarkerRST0 && m <= jpegMarkerRST7) {
			continue
		}
		if m == jpegMarkerEOI {
			break
		}
		if pos+2 > n {
			break
		}
		segLen := int(binary.BigEndian.Uint16(data[pos:]))
		if segLen < 2 || pos+segLen > n {
			break
		}
		seg := data[pos+2 : pos+segLen]
		pos += segLen
		switch {
		case m == jpegMarkerSOF0 || m == jpegMarkerSOF1 || m == jpegMarkerSOF2:
			if hasSOF || len(seg) < 6 {
				return ErrInvalid
			}
			if seg[0] != 8 {
				return nil
			}
			h = int(binary.BigEndian.Uint16(seg[1:3]))
			w = int(binary.BigEndian.Uint16(seg[3:5]))
			nc = int(seg[5])
			if w <= 0 || h <= 0 || len(seg) != 6+nc*3 {
				return ErrInvalid
			}
			if nc != 1 && nc != 3 && nc != 4 {
				return nil
			}
			hMax, vMax = 0, 0
			for i := range nc {
				o := 6 + i*3
				hv := seg[o+1]
				ch, cv := int(hv>>4), int(hv&0x0F)
				if ch <= 0 || cv <= 0 || ch > 4 || cv > 4 {
					return ErrInvalid
				}
				comps[i] = jpegDecComp{id: seg[o], h: ch, v: cv}
				if ch > hMax {
					hMax = ch
				}
				if cv > vMax {
					vMax = cv
				}
			}
			if nc == 1 {
				if _, _, err := surfaceByteLayout(w, h, PixelGray8); err != nil {
					return ErrInvalid
				}
			} else if nc == 4 {
				if _, _, err := surfaceByteLayout(w, h, PixelRGBA8Premul); err != nil {
					return ErrInvalid
				}
			} else {
				mcuW := uint64(hMax) * 8
				mcuH := uint64(vMax) * 8
				mxx := (uint64(w) + mcuW - 1) / mcuW
				myy := (uint64(h) + mcuH - 1) / mcuH
				yBytes := (mxx * mcuW) * (myy * mcuH)
				c1Bytes := (mxx * 8 * uint64(comps[1].h)) * (myy * 8 * uint64(comps[1].v))
				c2Bytes := (mxx * 8 * uint64(comps[2].h)) * (myy * 8 * uint64(comps[2].v))
				if yBytes > surfaceMaxAllocBytes || c1Bytes > surfaceMaxAllocBytes-yBytes || c2Bytes > surfaceMaxAllocBytes-yBytes-c1Bytes {
					return ErrInvalid
				}
				if colorNeedRGBA || transform == JPEGColorTransformNone {
					if _, _, err := surfaceByteLayout(w, h, PixelRGBA8Premul); err != nil {
						return ErrInvalid
					}
				}
			}
			hasSOF = true
			sofMarker = m
		case m == 0xC3 || (m >= 0xC5 && m <= 0xC7) || (m >= 0xC9 && m <= 0xCB) || (m >= 0xCD && m <= 0xCF):
			hasUnsupportedSOF = true
		case m == jpegMarkerSOS:
			if !hasSOF {
				if hasUnsupportedSOF {
					return nil
				}
				return ErrInvalid
			}
			if len(seg) < 4 {
				return ErrInvalid
			}
			ns := int(seg[0])
			if ns <= 0 || ns > nc || len(seg) != 4+ns*2 {
				return ErrInvalid
			}
			ss := seg[1+ns*2]
			se := seg[2+ns*2]
			var seen uint8
			var bPerMCU uint64
			singleIdx := -1
			for i := range ns {
				cs := seg[1+i*2]
				found := -1
				for j := range nc {
					if comps[j].id == cs {
						found = j
						break
					}
				}
				if found < 0 || seen&(1<<uint(found)) != 0 {
					return ErrInvalid
				}
				seen |= 1 << uint(found)
				bPerMCU += uint64(comps[found].h) * uint64(comps[found].v)
				singleIdx = found
			}
			var sosBlocks uint64
			if ns == 1 {
				c := comps[singleIdx]
				cw := (uint64(w)*uint64(c.h) + uint64(hMax) - 1) / uint64(hMax)
				ch := (uint64(h)*uint64(c.v) + uint64(vMax) - 1) / uint64(vMax)
				sosBlocks = ((cw + 7) / 8) * ((ch + 7) / 8)
			} else {
				mcuW := uint64(hMax) * 8
				mcuH := uint64(vMax) * 8
				mxx := (uint64(w) + mcuW - 1) / mcuW
				myy := (uint64(h) + mcuH - 1) / mcuH
				sosBlocks = mxx * myy * bPerMCU
			}
			var frameMinBlocks uint64
			for i := range nc {
				c := comps[i]
				cw := (uint64(w)*uint64(c.h) + uint64(hMax) - 1) / uint64(hMax)
				ch := (uint64(h)*uint64(c.v) + uint64(vMax) - 1) / uint64(vMax)
				frameMinBlocks += ((cw + 7) / 8) * ((ch + 7) / 8)
			}
			if pos >= n {
				return ErrInvalid
			}
			remBytes := uint64(n - pos)
			if sofMarker == jpegMarkerSOF0 || sofMarker == jpegMarkerSOF1 {
				minBlocks := max(frameMinBlocks, sosBlocks)
				needBytes := (minBlocks + 7) / 8
				if se > 0 {
					needBytes = (minBlocks + 3) / 4
				}
				if remBytes < needBytes {
					return ErrInvalid
				}
				return nil
			}
			if ss == 0 {
				if remBytes < (sosBlocks+7)/8 {
					return ErrInvalid
				}
				return nil
			}
			if !jpegProgressiveACFits(sosBlocks, remBytes) {
				return ErrInvalid
			}
			return nil
		}
	}
	if hasUnsupportedSOF && !hasSOF {
		return nil
	}
	return ErrInvalid
}

// decodeJPEGStdlibFallbackChecked 在执行安全边界与熵流理论下界校验后回退Go标准库image/jpeg.Decode
// 入参: data JPEG字节流, transform 色彩变换覆盖选项, colorNeedRGBA 3通道图像是否将转换为RGBA8表面
// 返回: image.Image 解码结果图像, error 解码错误
func decodeJPEGStdlibFallbackChecked(data []byte, transform JPEGColorTransform, colorNeedRGBA bool) (image.Image, error) {
	if err := validateJPEGStreamBounds(data, transform, colorNeedRGBA); err != nil {
		return nil, err
	}
	if transform == JPEGColorTransformAuto || len(data) < 2 || data[0] != 0xFF || data[1] != jpegMarkerSOI {
		return jpeg.Decode(bytes.NewReader(data))
	}
	nc, hasJFIF, adobeOffs, headerEnd := scanJPEGHeaderMeta(data)
	if nc == 4 {
		var code byte
		if transform == JPEGColorTransformYCbCr {
			code = 2
		}
		if len(adobeOffs) == 0 {
			marker := [16]byte{0xFF, jpegMarkerAPP14, 0x00, 0x0E, 'A', 'd', 'o', 'b', 'e', 0x00, 0x64, 0x00, 0x00, 0x00, 0x00, code}
			return jpeg.Decode(io.MultiReader(bytes.NewReader(data[:2]), bytes.NewReader(marker[:]), bytes.NewReader(data[2:])))
		}
		hdr := make([]byte, headerEnd)
		copy(hdr, data[:headerEnd])
		for _, off := range adobeOffs {
			hdr[off] = code
		}
		return jpeg.Decode(io.MultiReader(bytes.NewReader(hdr), bytes.NewReader(data[headerEnd:])))
	}
	if nc == 3 {
		var r io.Reader
		if !hasJFIF {
			jfif := [18]byte{0xFF, jpegMarkerAPP0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00}
			r = io.MultiReader(bytes.NewReader(data[:2]), bytes.NewReader(jfif[:]), bytes.NewReader(data[2:]))
		} else {
			r = bytes.NewReader(data)
		}
		img, err := jpeg.Decode(r)
		if err != nil {
			return nil, err
		}
		if transform == JPEGColorTransformNone {
			if ycbcr, ok := img.(*image.YCbCr); ok {
				return ycbcrToRawRGBA(ycbcr), nil
			}
		}
		return img, nil
	}
	return jpeg.Decode(bytes.NewReader(data))
}

// scanJPEGHeaderMeta 轻量扫描JPEG段头获取分量数、JFIF标记、Adobe APP14变换字节偏移与首个扫描段位置
// 入参: data JPEG字节流
// 返回: int 分量数, bool 是否存在JFIF APP0, []int Adobe APP14变换字节绝对偏移列表, int 段头结束偏移
func scanJPEGHeaderMeta(data []byte) (int, bool, []int, int) {
	n := len(data)
	pos := 2
	hasJFIF := false
	var adobeOffs []int
	nComp := 0
	for pos+2 <= n {
		if data[pos] != 0xFF {
			break
		}
		for pos < n && data[pos] == 0xFF {
			pos++
		}
		if pos >= n {
			break
		}
		m := data[pos]
		pos++
		if m == 0x00 || m == jpegMarkerTEM || (m >= jpegMarkerRST0 && m <= jpegMarkerRST7) {
			continue
		}
		if m == jpegMarkerEOI || m == jpegMarkerSOS || pos+2 > n {
			break
		}
		segLen := int(binary.BigEndian.Uint16(data[pos:]))
		if segLen < 2 || pos+segLen > n {
			break
		}
		segStart := pos + 2
		seg := data[segStart : pos+segLen]
		pos += segLen
		if m == jpegMarkerAPP0 && len(seg) >= 5 && seg[0] == 'J' && seg[1] == 'F' && seg[2] == 'I' && seg[3] == 'F' && seg[4] == 0 {
			hasJFIF = true
		} else if m == jpegMarkerAPP14 && len(seg) >= 12 && seg[0] == 'A' && seg[1] == 'd' && seg[2] == 'o' && seg[3] == 'b' && seg[4] == 'e' {
			adobeOffs = append(adobeOffs, segStart+11)
		} else if (m >= 0xC0 && m <= 0xC3) || (m >= 0xC5 && m <= 0xC7) || (m >= 0xC9 && m <= 0xCB) || (m >= 0xCD && m <= 0xCF) {
			if len(seg) >= 6 {
				nComp = int(seg[5])
			}
		}
	}
	return nComp, hasJFIF, adobeOffs, pos
}

// ycbcrToRawRGBA 将标准库解出的未变换3平面image.YCbCr按其子采样比直接映射为不透明RGB字节输出
// 入参: src 标准库YCbCr图像
// 返回: *image.RGBA 原始RGB图像
func ycbcrToRawRGBA(src *image.YCbCr) *image.RGBA {
	b := src.Rect
	out := image.NewRGBA(b)
	w, h := b.Dx(), b.Dy()
	for y := range h {
		sy := b.Min.Y + y
		yRow := src.Y[src.YOffset(b.Min.X, sy):]
		dRow := out.Pix[out.PixOffset(b.Min.X, sy):]
		if src.SubsampleRatio == image.YCbCrSubsampleRatio444 {
			cOff := src.COffset(b.Min.X, sy)
			cbRow := src.Cb[cOff:]
			crRow := src.Cr[cOff:]
			for x := range w {
				o := x * 4
				dRow[o] = yRow[x]
				dRow[o+1] = cbRow[x]
				dRow[o+2] = crRow[x]
				dRow[o+3] = 255
			}
			continue
		}
		for x := range w {
			co := src.COffset(b.Min.X+x, sy)
			o := x * 4
			dRow[o] = yRow[x]
			dRow[o+1] = src.Cb[co]
			dRow[o+2] = src.Cr[co]
			dRow[o+3] = 255
		}
	}
	return out
}

// DecodeJPEGToSurface 高速解码JPEG字节流并直接输出像素表面，单分量灰度输出PixelGray8，其余输出不透明PixelRGBA8Premul
// 入参: data JPEG原始字节切片, opts 解码选项
// 返回: *Surface 像素表面, error 解码错误
func DecodeJPEGToSurface(data []byte, opts JPEGDecodeOptions) (*Surface, error) {
	return DecodeJPEGToSurfaceContext(context.Background(), data, opts)
}

// DecodeJPEGToSurfaceContext 高速解码JPEG字节流并直接输出像素表面，单分量灰度输出PixelGray8，其余输出不透明PixelRGBA8Premul，消除中间YCbCr整图分配并响应Context取消
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项
// 返回: *Surface 像素表面, error 解码或取消错误
func DecodeJPEGToSurfaceContext(ctx context.Context, data []byte, opts JPEGDecodeOptions) (*Surface, error) {
	return decodeJPEGToSurfaceInternal(ctx, data, opts, false)
}

// DecodeJPEGToSurfacePooled 高速解码JPEG字节流并直接输出可归还池化像素表面，单分量灰度输出PixelGray8，其余输出不透明PixelRGBA8Premul
// 入参: data JPEG原始字节切片, opts 解码选项
// 返回: *Surface 池化像素表面, error 解码错误
func DecodeJPEGToSurfacePooled(data []byte, opts JPEGDecodeOptions) (*Surface, error) {
	return DecodeJPEGToSurfacePooledContext(context.Background(), data, opts)
}

// DecodeJPEGToSurfacePooledContext 高速解码JPEG字节流并直接输出可归还池化像素表面，单分量灰度输出PixelGray8，其余输出不透明PixelRGBA8Premul，使用完毕可调用Release归还
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项
// 返回: *Surface 池化像素表面, error 解码或取消错误
func DecodeJPEGToSurfacePooledContext(ctx context.Context, data []byte, opts JPEGDecodeOptions) (*Surface, error) {
	return decodeJPEGToSurfaceInternal(ctx, data, opts, true)
}

// decodeJPEGToSurfaceInternal 执行JPEG直解至普通或池化不透明表面的公共实现（单分量灰度直出PixelGray8，其余直出PixelRGBA8Premul）
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项, pooled 是否使用分档缓冲池分配
// 返回: *Surface 像素表面, error 解码或取消错误
func decodeJPEGToSurfaceInternal(ctx context.Context, data []byte, opts JPEGDecodeOptions, pooled bool) (*Surface, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(data) < 4 {
		return nil, ErrInvalid
	}
	frame := acquireJPEGDecFrame()
	if parseJPEGBaselineHeader(data, frame, opts.ColorTransform) && (frame.colorMode == jpegModeGray || frame.colorMode == jpegModeYCbCr || frame.colorMode == jpegModeRGB) {
		if !jpegBaselineEntropyOK(frame, len(data)) {
			releaseJPEGDecFrame(frame)
			return nil, ErrInvalid
		}
		outGray := frame.colorMode == jpegModeGray
		fmt := PixelRGBA8Premul
		if outGray {
			fmt = PixelGray8
		}
		var surf *Surface
		var err error
		if pooled {
			surf, err = acquireSurfaceRaw(frame.width, frame.height, fmt, SRGB())
		} else {
			surf, err = NewSurface(frame.width, frame.height, fmt, SRGB())
		}
		if err != nil {
			releaseJPEGDecFrame(frame)
			return nil, err
		}
		surf.Opaque = true
		decOK, cerr := decodeJPEGBaselinePixels(ctx, data, frame, surf.Data, surf.Stride, outGray, opts.Workers)
		releaseJPEGDecFrame(frame)
		if cerr != nil {
			surf.Release()
			return nil, cerr
		}
		if decOK {
			return surf, nil
		}
		surf.Release()
	} else {
		releaseJPEGDecFrame(frame)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	img, err := decodeJPEGStdlibFallbackChecked(data, opts.ColorTransform, true)
	if err != nil {
		return nil, err
	}
	var surf *Surface
	if pooled {
		surf, err = SurfaceFromImagePooledContext(ctx, img, SRGB())
	} else {
		surf, err = SurfaceFromImageContext(ctx, img, SRGB())
	}
	if err != nil {
		return nil, err
	}
	surf.Opaque = true
	return surf, nil
}

// acquireJPEGDecFrame 从对象池借用并清零帧级解码元数据与表结构
// 返回: *jpegDecFrame 帧解码状态
func acquireJPEGDecFrame() *jpegDecFrame {
	f := jpegDecFramePool.Get().(*jpegDecFrame)
	f.width = 0
	f.height = 0
	f.nComp = 0
	f.colorMode = 0
	f.ri = 0
	f.hasJFIF = false
	f.hasAdobe = false
	f.adobeTransform = 0
	f.scanStart = 0
	f.qtValid = [4]bool{}
	for i := range 4 {
		f.dcHuff[i].valid = false
		f.acHuff[i].valid = false
	}
	return f
}

// releaseJPEGDecFrame 归还帧级解码结构至对象池
// 入参: f 帧解码状态
func releaseJPEGDecFrame(f *jpegDecFrame) {
	if f != nil {
		jpegDecFramePool.Put(f)
	}
}

// parseJPEGBaselineHeader 解析JPEG段头并判断是否满足8-bit Baseline DCT Gray/YCbCr/RGB/CMYK/YCCK快路径条件
// 入参: data JPEG原始字节切片, f 输出帧头结构, transform 色彩变换覆盖选项
// 返回: bool 是否可使用快速Baseline解码路径
func parseJPEGBaselineHeader(data []byte, f *jpegDecFrame, transform JPEGColorTransform) bool {
	n := len(data)
	if n < 4 || data[0] != 0xFF || data[1] != jpegMarkerSOI {
		return false
	}
	pos := 2
	hasSOF0 := false
	for pos < n {
		if data[pos] != 0xFF {
			return false
		}
		for pos < n && data[pos] == 0xFF {
			pos++
		}
		if pos >= n {
			return false
		}
		marker := data[pos]
		pos++
		if marker == 0x00 || marker == jpegMarkerTEM {
			continue
		}
		if marker == jpegMarkerEOI {
			return false
		}
		if marker >= jpegMarkerRST0 && marker <= jpegMarkerRST7 {
			continue
		}
		if pos+2 > n {
			return false
		}
		segLen := int(binary.BigEndian.Uint16(data[pos:]))
		if segLen < 2 || pos+segLen > n {
			return false
		}
		seg := data[pos+2 : pos+segLen]
		pos += segLen
		switch marker {
		case jpegMarkerDQT:
			if !parseJPEGDQT(seg, f) {
				return false
			}
		case jpegMarkerDHT:
			if !parseJPEGDHT(seg, f) {
				return false
			}
		case jpegMarkerDRI:
			if len(seg) != 2 {
				return false
			}
			f.ri = int(binary.BigEndian.Uint16(seg))
		case jpegMarkerAPP0:
			if len(seg) >= 5 && seg[0] == 'J' && seg[1] == 'F' && seg[2] == 'I' && seg[3] == 'F' && seg[4] == 0 {
				f.hasJFIF = true
			}
		case jpegMarkerAPP14:
			if len(seg) >= 12 && seg[0] == 'A' && seg[1] == 'd' && seg[2] == 'o' && seg[3] == 'b' && seg[4] == 'e' {
				f.hasAdobe = true
				f.adobeTransform = seg[11]
			}
		case jpegMarkerSOF0:
			if hasSOF0 || len(seg) < 6 {
				return false
			}
			if seg[0] != 8 {
				return false
			}
			h := int(binary.BigEndian.Uint16(seg[1:3]))
			w := int(binary.BigEndian.Uint16(seg[3:5]))
			nc := int(seg[5])
			if w <= 0 || h <= 0 || (nc != 1 && nc != 3 && nc != 4) || len(seg) != 6+nc*3 {
				return false
			}
			f.width = w
			f.height = h
			f.nComp = nc
			for i := range nc {
				o := 6 + i*3
				hv := seg[o+1]
				ch, cv := int(hv>>4), int(hv&0x0F)
				tq := int(seg[o+2])
				if ch <= 0 || cv <= 0 || tq >= 4 {
					return false
				}
				f.comps[i] = jpegDecComp{id: seg[o], h: ch, v: cv, qtIdx: tq}
			}
			if nc == 1 {
				f.comps[0].h, f.comps[0].v = 1, 1
			} else if nc == 3 {
				h0, v0 := f.comps[0].h, f.comps[0].v
				if f.comps[1].h != 1 || f.comps[1].v != 1 || f.comps[2].h != 1 || f.comps[2].v != 1 {
					return false
				}
				if !((h0 == 1 && v0 == 1) || (h0 == 2 && v0 == 1) || (h0 == 1 && v0 == 2) || (h0 == 2 && v0 == 2)) {
					return false
				}
			} else {
				h0, v0 := f.comps[0].h, f.comps[0].v
				if f.comps[1].h != 1 || f.comps[1].v != 1 || f.comps[2].h != 1 || f.comps[2].v != 1 || f.comps[3].h != h0 || f.comps[3].v != v0 {
					return false
				}
				if !((h0 == 1 && v0 == 1) || (h0 == 2 && v0 == 1) || (h0 == 1 && v0 == 2) || (h0 == 2 && v0 == 2)) {
					return false
				}
			}
			hasSOF0 = true
		case jpegMarkerSOS:
			if !hasSOF0 || len(seg) < 4 {
				return false
			}
			switch f.nComp {
			case 1:
				f.colorMode = jpegModeGray
			case 3:
				switch transform {
				case JPEGColorTransformNone:
					f.colorMode = jpegModeRGB
				case JPEGColorTransformYCbCr:
					f.colorMode = jpegModeYCbCr
				default:
					if !f.hasJFIF && ((f.hasAdobe && f.adobeTransform == 0) || (f.comps[0].id == 'R' && f.comps[1].id == 'G' && f.comps[2].id == 'B')) {
						f.colorMode = jpegModeRGB
					} else {
						f.colorMode = jpegModeYCbCr
					}
				}
			case 4:
				switch transform {
				case JPEGColorTransformNone:
					f.colorMode = jpegModeCMYK
				case JPEGColorTransformYCbCr:
					f.colorMode = jpegModeYCCK
				default:
					if !f.hasAdobe {
						return false
					}
					if f.adobeTransform == 0 {
						f.colorMode = jpegModeCMYK
					} else {
						f.colorMode = jpegModeYCCK
					}
				}
			default:
				return false
			}
			ns := int(seg[0])
			if ns != f.nComp || len(seg) != 4+ns*2 {
				return false
			}
			if seg[1+ns*2] != 0 || seg[2+ns*2] != 63 || seg[3+ns*2] != 0 {
				return false
			}
			for i := range ns {
				cs := seg[1+i*2]
				if cs != f.comps[i].id {
					return false
				}
				tdta := seg[2+i*2]
				td, ta := int(tdta>>4), int(tdta&0x0F)
				if td >= 4 || ta >= 4 || !f.qtValid[f.comps[i].qtIdx] || !f.dcHuff[td].valid || !f.acHuff[ta].valid {
					return false
				}
				f.comps[i].dcTab = td
				f.comps[i].acTab = ta
			}
			f.scanStart = pos
			return true
		case jpegMarkerCOM:
			continue
		default:
			if marker >= jpegMarkerAPP0 && marker <= 0xEF {
				continue
			}
			return false
		}
	}
	return false
}

// parseJPEGDQT 解析单个或多个8位量化表并按ZigZag顺序存入帧结构
// 入参: seg DQT段载荷, f 目标帧结构
// 返回: bool 是否为合法8位量化表段
func parseJPEGDQT(seg []byte, f *jpegDecFrame) bool {
	i := 0
	for i < len(seg) {
		pqTq := seg[i]
		i++
		pq := pqTq >> 4
		tq := int(pqTq & 0x0F)
		if pq != 0 || tq >= 4 || i+64 > len(seg) {
			return false
		}
		qt := &f.qt[tq]
		for k := range 64 {
			qt[k] = int32(seg[i+k])
		}
		f.qtValid[tq] = true
		i += 64
	}
	return i == len(seg)
}

// parseJPEGDHT 解析单个或多个Huffman码表并构建10位快速查找表与11..16位规范查找表
// 入参: seg DHT段载荷, f 目标帧结构
// 返回: bool 是否为合法Huffman段
func parseJPEGDHT(seg []byte, f *jpegDecFrame) bool {
	i := 0
	for i < len(seg) {
		if i+17 > len(seg) {
			return false
		}
		tcTh := seg[i]
		tc := tcTh >> 4
		th := int(tcTh & 0x0F)
		if tc > 1 || th >= 4 {
			return false
		}
		counts := seg[i+1 : i+17]
		i += 17
		total := 0
		for _, c := range counts {
			total += int(c)
		}
		if total > 256 || i+total > len(seg) {
			return false
		}
		vals := seg[i : i+total]
		i += total
		var h *jpegDecHuff
		if tc == 0 {
			h = &f.dcHuff[th]
		} else {
			h = &f.acHuff[th]
		}
		if !buildJPEGDecHuff(h, counts, vals) {
			return false
		}
	}
	return i == len(seg)
}

// buildJPEGDecHuff 根据DHT码长分布与符号表构建10位快速LUT和16位规范解码索引
// 入参: h 目标解码表, counts 各码长符号数(16字节), vals 符号序列
// 返回: bool 码树是否合法无溢出
func buildJPEGDecHuff(h *jpegDecHuff, counts, vals []byte) bool {
	clear(h.lut[:])
	copy(h.vals[:], vals)
	code := uint32(0)
	vi := 0
	for length := 1; length <= 16; length++ {
		cnt := int(counts[length-1])
		if cnt == 0 {
			h.maxCode[length-1] = -1
			h.valOffset[length-1] = 0
		} else {
			if code+uint32(cnt) > (uint32(1) << uint(length)) {
				return false
			}
			h.valOffset[length-1] = int32(vi) - int32(code)
			h.maxCode[length-1] = int32(code) + int32(cnt) - 1
			if length <= jpegDecLutBits {
				shift := uint(jpegDecLutBits - length)
				fill := 1 << shift
				lenPack := uint16(length) << 8
				for range cnt {
					entry := lenPack | uint16(vals[vi])
					base := int(code) << shift
					for k := range fill {
						h.lut[base+k] = entry
					}
					code++
					vi++
				}
			} else {
				code += uint32(cnt)
				vi += cnt
			}
		}
		code <<= 1
	}
	h.valid = true
	return true
}

// decodeJPEGBlock 使用局部寄存器位流、64-bit SWAR批量56-bit补位与10位LUT内联快路径解码单个8x8块并反量化
// 入参: br 位流读取器, dcH DC解码表, acH AC解码表, qt 量化表(ZigZag序), prevDC 上一块DC值, blk 自然序反量化系数缓冲
// 返回: int32 更新后DC值, uint8 非零行位图, bool 是否仅含DC非零项, uint8 若纯DC块时的8位输出值
func decodeJPEGBlock(br *jpegBitReader, dcH, acH *jpegDecHuff, qt *[64]int32, prevDC int32, blk *[64]int32) (int32, uint8, bool, uint8) {
	data := br.data
	pos := br.pos
	end := br.end
	bits := br.bits
	nBits := br.nBits
	marker := br.marker
	if nBits < 32 {
		if marker == 0 && pos+8 <= end {
			w := binary.BigEndian.Uint64(data[pos:])
			if ((^w - 0x0101010101010101) & w & 0x8080808080808080) == 0 {
				addBytes := (63 - nBits) >> 3
				addBits := addBytes << 3
				bits |= (w >> (64 - addBits)) << (64 - nBits - addBits)
				nBits += addBits
				pos += int(addBytes)
			} else {
				br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
				br.refill()
				pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
			}
		} else {
			br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
			br.refill()
			pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
		}
	}
	var s byte
	if entry := dcH.lut[bits>>(64-jpegDecLutBits)]; entry != 0 {
		n := uint(entry >> 8)
		if n > nBits {
			br.err = true
			return prevDC, 0, false, 0
		}
		bits <<= n
		nBits -= n
		s = byte(entry)
	} else {
		br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
		s = br.decodeHuff(dcH)
		if br.err {
			return prevDC, 0, false, 0
		}
		pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
	}
	if s > 11 {
		br.err = true
		return prevDC, 0, false, 0
	}
	dc := prevDC
	if s > 0 {
		sn := uint(s)
		if nBits < sn {
			br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
			br.refill()
			pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
			if nBits < sn {
				br.err = true
				return prevDC, 0, false, 0
			}
		}
		signMask := int32(int64(bits) >> 63)
		raw := int32(bits >> (64 - sn))
		bits <<= sn
		nBits -= sn
		dc += raw + (^signMask & ((-1 << sn) + 1))
	}
	if nBits < 32 {
		if marker == 0 && pos+8 <= end {
			w := binary.BigEndian.Uint64(data[pos:])
			if ((^w - 0x0101010101010101) & w & 0x8080808080808080) == 0 {
				addBytes := (63 - nBits) >> 3
				addBits := addBytes << 3
				bits |= (w >> (64 - addBits)) << (64 - nBits - addBits)
				nBits += addBits
				pos += int(addBytes)
			} else {
				br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
				br.refill()
				pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
			}
		} else {
			br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
			br.refill()
			pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
		}
	}
	acLUT := &acH.lut
	var rs byte
	if entry := acLUT[bits>>(64-jpegDecLutBits)]; entry != 0 {
		n := uint(entry >> 8)
		if n > nBits {
			br.err = true
			return dc, 0, false, 0
		}
		bits <<= n
		nBits -= n
		rs = byte(entry)
	} else {
		br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
		rs = br.decodeHuff(acH)
		if br.err {
			return dc, 0, false, 0
		}
		pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
	}
	if rs == 0 {
		br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
		return dc, 0, true, jpegClampU8(((dc*qt[0] + 4) >> 3) + 128)
	}
	clear(blk[:])
	blk[0] = dc * qt[0]
	var rowNZ uint8 = 1
	k := 1
	for {
		r := int(rs >> 4)
		sz := uint(rs & 0x0F)
		if sz == 0 {
			if r != 15 {
				break
			}
			k += 16
			if k >= 64 {
				break
			}
		} else {
			k += r
			if k >= 64 {
				br.err = true
				return dc, 0, false, 0
			}
			if nBits < sz {
				br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
				br.refill()
				pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
				if nBits < sz {
					br.err = true
					return dc, 0, false, 0
				}
			}
			signMask := int32(int64(bits) >> 63)
			raw := int32(bits >> (64 - sz))
			bits <<= sz
			nBits -= sz
			v := raw + (^signMask & ((-1 << sz) + 1))
			nat := jpegNaturalOrder[k]
			blk[nat] = v * qt[k]
			rowNZ |= 1 << (nat >> 3)
			k++
			if k >= 64 {
				break
			}
		}
		if nBits < 26 {
			if marker == 0 && pos+8 <= end {
				w := binary.BigEndian.Uint64(data[pos:])
				if ((^w - 0x0101010101010101) & w & 0x8080808080808080) == 0 {
					addBytes := (63 - nBits) >> 3
					addBits := addBytes << 3
					bits |= (w >> (64 - addBits)) << (64 - nBits - addBits)
					nBits += addBits
					pos += int(addBytes)
				} else {
					br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
					br.refill()
					pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
				}
			} else {
				br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
				br.refill()
				pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
			}
		}
		if entry := acLUT[bits>>(64-jpegDecLutBits)]; entry != 0 {
			n := uint(entry >> 8)
			if n > nBits {
				br.err = true
				return dc, 0, false, 0
			}
			bits <<= n
			nBits -= n
			rs = byte(entry)
		} else {
			br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
			rs = br.decodeHuff(acH)
			if br.err {
				return dc, 0, false, 0
			}
			pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
		}
		if rs == 0 {
			break
		}
	}
	br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
	return dc, rowNZ, false, 0
}

// jpegClampU8 将IDCT输出整数无分支裁剪至[0,255]字节
// 入参: v 整数像素值
// 返回: uint8 裁剪后字节
func jpegClampU8(v int32) uint8 {
	if uint32(v)&^uint32(0xFF) == 0 {
		return uint8(v)
	}
	if v < 0 {
		return 0
	}
	return 255
}

// jpegIDCTLLM 执行严格符合ITU-T T.81 IEEE 1180精度的8x8二维IDCT，仅第0行非零时纯寄存器1D直出，其余优先调度AVX2/NEON内核并按需回退int64标量实现
// 入参: src 自然序反量化8x8系数, ws 复用64项int64工作区, rowNZ 非零行位图, dst 输出8x8字节块
func jpegIDCTLLM(src *[64]int32, ws *[64]int64, rowNZ uint8, dst *[64]uint8) {
	if rowNZ == 1 {
		jpegIDCTRow0Only(src, dst)
		return
	}
	if rowNZ > 1 && simdJPEGIDCTLLM(src, dst) {
		return
	}
	jpegIDCTLLMScalar(src, ws, rowNZ, dst)
}

// jpegIDCTRow0Only 在仅第0行存在非零系数时纯寄存器执行1D IDCT并打包uint64直接铺满8x8块，零工作区读写与清零开销
// 入参: src 自然序反量化8x8系数, dst 输出8x8字节块
func jpegIDCTRow0Only(src *[64]int32, dst *[64]uint8) {
	s0 := int64(src[0])
	s1 := int64(src[1])
	s2 := int64(src[2])
	s3 := int64(src[3])
	s4 := int64(src[4])
	s5 := int64(src[5])
	s6 := int64(src[6])
	s7 := int64(src[7])
	var row64 uint64
	if s1|s2|s3|s4|s5|s6|s7 == 0 {
		v := jpegClampU8(int32((((s0 << 15) + (1 << 17)) >> 18) + 128))
		row64 = uint64(v) * 0x0101010101010101
	} else {
		z1 := (s2 + s6) * idctFix0541
		tmp2 := z1 - s6*idctFix1847
		tmp3 := z1 + s2*idctFix0765
		tmp0 := (s0 + s4) << 15
		tmp1 := (s0 - s4) << 15
		tmp10 := tmp0 + tmp3
		tmp13 := tmp0 - tmp3
		tmp11 := tmp1 + tmp2
		tmp12 := tmp1 - tmp2
		tmp0 = s7
		tmp1 = s5
		tmp2 = s3
		tmp3 = s1
		z1 = tmp0 + tmp3
		z2 := tmp1 + tmp2
		z3 := tmp0 + tmp2
		z4 := tmp1 + tmp3
		z5 := (z3 + z4) * idctFix1175
		tmp0 *= idctFix0298
		tmp1 *= idctFix2053
		tmp2 *= idctFix3072
		tmp3 *= idctFix1501
		z1 *= -idctFix0899
		z2 *= -idctFix2562
		z3 *= -idctFix1961
		z4 *= -idctFix0390
		z3 += z5
		z4 += z5
		tmp0 += z1 + z3
		tmp1 += z2 + z4
		tmp2 += z2 + z3
		tmp3 += z1 + z4
		const rnd = 1 << 17
		v0 := uint64(jpegClampU8(int32(((tmp10 + tmp3 + rnd) >> 18) + 128)))
		v7 := uint64(jpegClampU8(int32(((tmp10 - tmp3 + rnd) >> 18) + 128)))
		v1 := uint64(jpegClampU8(int32(((tmp11 + tmp2 + rnd) >> 18) + 128)))
		v6 := uint64(jpegClampU8(int32(((tmp11 - tmp2 + rnd) >> 18) + 128)))
		v2 := uint64(jpegClampU8(int32(((tmp12 + tmp1 + rnd) >> 18) + 128)))
		v5 := uint64(jpegClampU8(int32(((tmp12 - tmp1 + rnd) >> 18) + 128)))
		v3 := uint64(jpegClampU8(int32(((tmp13 + tmp0 + rnd) >> 18) + 128)))
		v4 := uint64(jpegClampU8(int32(((tmp13 - tmp0 + rnd) >> 18) + 128)))
		row64 = v0 | v1<<8 | v2<<16 | v3<<24 | v4<<32 | v5<<40 | v6<<48 | v7<<56
	}
	binary.LittleEndian.PutUint64(dst[0:], row64)
	binary.LittleEndian.PutUint64(dst[8:], row64)
	binary.LittleEndian.PutUint64(dst[16:], row64)
	binary.LittleEndian.PutUint64(dst[24:], row64)
	binary.LittleEndian.PutUint64(dst[32:], row64)
	binary.LittleEndian.PutUint64(dst[40:], row64)
	binary.LittleEndian.PutUint64(dst[48:], row64)
	binary.LittleEndian.PutUint64(dst[56:], row64)
}

// jpegIDCTLLMScalar 执行无截断15位定点int64标量8x8二维IDCT，按非零行位图跳过空行并复用工作区
// 入参: src 自然序反量化8x8系数, ws 复用64项int64工作区, rowNZ 非零行位图, dst 输出8x8字节块
func jpegIDCTLLMScalar(src *[64]int32, ws *[64]int64, rowNZ uint8, dst *[64]uint8) {
	for y := range 8 {
		w := ws[y*8 : y*8+8]
		if (rowNZ & (1 << y)) == 0 {
			w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7] = 0, 0, 0, 0, 0, 0, 0, 0
			continue
		}
		r := src[y*8 : y*8+8]
		s0 := int64(r[0])
		s1 := int64(r[1])
		s2 := int64(r[2])
		s3 := int64(r[3])
		s4 := int64(r[4])
		s5 := int64(r[5])
		s6 := int64(r[6])
		s7 := int64(r[7])
		if s1|s2|s3|s4|s5|s6|s7 == 0 {
			dc := s0 << 15
			w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7] = dc, dc, dc, dc, dc, dc, dc, dc
			continue
		}
		z1 := (s2 + s6) * idctFix0541
		tmp2 := z1 - s6*idctFix1847
		tmp3 := z1 + s2*idctFix0765
		tmp0 := (s0 + s4) << 15
		tmp1 := (s0 - s4) << 15
		tmp10 := tmp0 + tmp3
		tmp13 := tmp0 - tmp3
		tmp11 := tmp1 + tmp2
		tmp12 := tmp1 - tmp2
		tmp0 = s7
		tmp1 = s5
		tmp2 = s3
		tmp3 = s1
		z1 = tmp0 + tmp3
		z2 := tmp1 + tmp2
		z3 := tmp0 + tmp2
		z4 := tmp1 + tmp3
		z5 := (z3 + z4) * idctFix1175
		tmp0 *= idctFix0298
		tmp1 *= idctFix2053
		tmp2 *= idctFix3072
		tmp3 *= idctFix1501
		z1 *= -idctFix0899
		z2 *= -idctFix2562
		z3 *= -idctFix1961
		z4 *= -idctFix0390
		z3 += z5
		z4 += z5
		tmp0 += z1 + z3
		tmp1 += z2 + z4
		tmp2 += z2 + z3
		tmp3 += z1 + z4
		w[0] = tmp10 + tmp3
		w[7] = tmp10 - tmp3
		w[1] = tmp11 + tmp2
		w[6] = tmp11 - tmp2
		w[2] = tmp12 + tmp1
		w[5] = tmp12 - tmp1
		w[3] = tmp13 + tmp0
		w[4] = tmp13 - tmp0
	}
	if rowNZ == 1 {
		for x := range 8 {
			v := jpegClampU8(int32(((ws[x] + (1 << 17)) >> 18) + 128))
			dst[x] = v
			dst[8+x] = v
			dst[16+x] = v
			dst[24+x] = v
			dst[32+x] = v
			dst[40+x] = v
			dst[48+x] = v
			dst[56+x] = v
		}
		return
	}
	for x := range 8 {
		w0 := ws[x]
		w1 := ws[8+x]
		w2 := ws[16+x]
		w3 := ws[24+x]
		w4 := ws[32+x]
		w5 := ws[40+x]
		w6 := ws[48+x]
		w7 := ws[56+x]
		if w1|w2|w3|w4|w5|w6|w7 == 0 {
			v := jpegClampU8(int32(((w0 + (1 << 17)) >> 18) + 128))
			dst[x] = v
			dst[8+x] = v
			dst[16+x] = v
			dst[24+x] = v
			dst[32+x] = v
			dst[40+x] = v
			dst[48+x] = v
			dst[56+x] = v
			continue
		}
		z1 := (w2 + w6) * idctFix0541
		tmp2 := z1 - w6*idctFix1847
		tmp3 := z1 + w2*idctFix0765
		tmp0 := (w0 + w4) << 15
		tmp1 := (w0 - w4) << 15
		tmp10 := tmp0 + tmp3 + (1 << 32)
		tmp13 := tmp0 - tmp3 + (1 << 32)
		tmp11 := tmp1 + tmp2 + (1 << 32)
		tmp12 := tmp1 - tmp2 + (1 << 32)
		tmp0 = w7
		tmp1 = w5
		tmp2 = w3
		tmp3 = w1
		z1 = tmp0 + tmp3
		z2 := tmp1 + tmp2
		z3 := tmp0 + tmp2
		z4 := tmp1 + tmp3
		z5 := (z3 + z4) * idctFix1175
		tmp0 *= idctFix0298
		tmp1 *= idctFix2053
		tmp2 *= idctFix3072
		tmp3 *= idctFix1501
		z1 *= -idctFix0899
		z2 *= -idctFix2562
		z3 *= -idctFix1961
		z4 *= -idctFix0390
		z3 += z5
		z4 += z5
		tmp0 += z1 + z3
		tmp1 += z2 + z4
		tmp2 += z2 + z3
		tmp3 += z1 + z4
		dst[x] = jpegClampU8(int32(((tmp10 + tmp3) >> 33) + 128))
		dst[56+x] = jpegClampU8(int32(((tmp10 - tmp3) >> 33) + 128))
		dst[8+x] = jpegClampU8(int32(((tmp11 + tmp2) >> 33) + 128))
		dst[48+x] = jpegClampU8(int32(((tmp11 - tmp2) >> 33) + 128))
		dst[16+x] = jpegClampU8(int32(((tmp12 + tmp1) >> 33) + 128))
		dst[40+x] = jpegClampU8(int32(((tmp12 - tmp1) >> 33) + 128))
		dst[24+x] = jpegClampU8(int32(((tmp13 + tmp0) >> 33) + 128))
		dst[32+x] = jpegClampU8(int32(((tmp13 - tmp0) >> 33) + 128))
	}
}

// fillBlockU8 将8x8字节块全部填充为单值
// 入参: blk 字节块指针, v 填充字节
func fillBlockU8(blk *[64]uint8, v uint8) {
	w := uint64(v) * 0x0101010101010101
	for i := 0; i < 64; i += 8 {
		binary.LittleEndian.PutUint64(blk[i:], w)
	}
}

// scanJPEGRSTSpans 扫描熵流中的DRI复位标记位置以切分可并发解码的独立区间
// 入参: data JPEG完整字节流, start 熵流起点, expectedCount 预期区间数
// 返回: []jpegRSTSpan 区间切片, bool 是否精确匹配预期复位结构
func scanJPEGRSTSpans(data []byte, start, expectedCount int) ([]jpegRSTSpan, bool) {
	spans := make([]jpegRSTSpan, 0, expectedCount)
	segStart := start
	rstIdx := 0
	pos := start
	n := len(data)
	for pos < n {
		idx := bytes.IndexByte(data[pos:], 0xFF)
		if idx < 0 {
			break
		}
		markPos := pos + idx
		p := markPos + 1
		for p < n && data[p] == 0xFF {
			p++
		}
		if p >= n {
			break
		}
		b := data[p]
		p++
		if b == 0x00 {
			pos = p
			continue
		}
		if b == byte(jpegMarkerRST0+(rstIdx&7)) {
			spans = append(spans, jpegRSTSpan{start: segStart, end: markPos})
			segStart = p
			rstIdx++
			pos = p
			continue
		}
		if b == jpegMarkerEOI {
			spans = append(spans, jpegRSTSpan{start: segStart, end: markPos})
			return spans, len(spans) == expectedCount
		}
		return nil, false
	}
	if segStart < n {
		spans = append(spans, jpegRSTSpan{start: segStart, end: n})
	}
	return spans, len(spans) == expectedCount
}

// decodeJPEGBaselinePixels 解码Baseline DCT全部MCU并直出Gray8或RGBA8目标缓冲，含DRI按区间并发，无DRI大图启用环形条带流水线并发IDCT与色彩转换
// 入参: ctx 取消Context, data JPEG原始字节, f 帧解码配置, dst 目标像素切片, stride 目标行跨度, outGray 是否输出单字节Gray8, workers 并行Worker数
// 返回: bool 是否解码成功(false表示平滑回退标准库), error Context取消错误
func decodeJPEGBaselinePixels(ctx context.Context, data []byte, f *jpegDecFrame, dst []byte, stride int, outGray bool, workers int) (bool, error) {
	mcuW := f.comps[0].h * 8
	mcuH := f.comps[0].v * 8
	mcuCols := (f.width + mcuW - 1) / mcuW
	mcuRows := (f.height + mcuH - 1) / mcuH
	totalMCUs := mcuCols * mcuRows
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	if f.ri > 0 && workers > 1 && totalMCUs >= f.ri*2 && totalMCUs >= 256 {
		numIntervals := (totalMCUs + f.ri - 1) / f.ri
		if spans, ok := scanJPEGRSTSpans(data, f.scanStart, numIntervals); ok {
			return decodeJPEGRSTParallel(ctx, data, f, spans, mcuW, mcuH, mcuCols, totalMCUs, dst, stride, outGray, min(workers, numIntervals))
		}
	}
	if f.ri == 0 && workers > 1 && totalMCUs >= 512 {
		return decodeJPEGBaselinePipeline(ctx, data, f, mcuW, mcuH, mcuCols, totalMCUs, dst, stride, outGray, workers)
	}
	work := jpegDecWorkPool.Get().(*jpegDecMCUWork)
	defer jpegDecWorkPool.Put(work)
	br := jpegBitReader{data: data, pos: f.scanStart, end: len(data)}
	var prevDC [4]int32
	rstCount := 0
	rstIdx := 0
	mx, my := 0, 0
	mcuRowW := mcuCols * mcuW
	for mcuIdx := range totalMCUs {
		if mcuIdx&255 == 0 {
			if err := ctx.Err(); err != nil {
				return false, err
			}
		}
		if f.ri > 0 && rstCount == f.ri {
			if !br.syncRestart(byte(jpegMarkerRST0 + (rstIdx & 7))) {
				return false, nil
			}
			prevDC = [4]int32{}
			rstCount = 0
			rstIdx++
		}
		if !decodeAndWriteMCU(&br, f, work, &prevDC, dst, stride, mx, my, outGray) {
			return false, nil
		}
		mx += mcuW
		if mx == mcuRowW {
			mx = 0
			my += mcuH
		}
		rstCount++
	}
	return true, nil
}

// acquireJPEGDecPipeSlot 从对象池借用无DRI流水线环形槽并按块容量预留空间
// 入参: maxCoeffs 单槽最大非纯DC块数
// 返回: *jpegDecPipeSlot 环形槽指针
func acquireJPEGDecPipeSlot(maxCoeffs int) *jpegDecPipeSlot {
	slot := jpegDecPipeSlotPool.Get().(*jpegDecPipeSlot)
	if cap(slot.coeffs) < maxCoeffs {
		slot.coeffs = make([][64]int32, maxCoeffs)
	} else {
		slot.coeffs = slot.coeffs[:maxCoeffs]
	}
	slot.nMCU = 0
	return slot
}

// releaseJPEGDecPipeSlot 将环形槽归还对象池并拒绝回收异常超大缓冲
// 入参: slot 待归还环形槽
func releaseJPEGDecPipeSlot(slot *jpegDecPipeSlot) {
	if slot == nil || cap(slot.coeffs) > jpegDecPipeBatchMCUs*10 {
		return
	}
	slot.nMCU = 0
	slot.coeffs = slot.coeffs[:0]
	jpegDecPipeSlotPool.Put(slot)
}

// decodeJPEGBaselinePipeline 在无DRI大图下采用有界环形条带流水线分离顺序熵解码与多核并发IDCT及色彩空间转换
// 入参: ctx 取消Context, data JPEG原始字节, f 帧配置, mcuW/mcuH/mcuCols/totalMCUs MCU几何参数, dst 目标缓冲, stride 行跨度, outGray 是否输出Gray8, workers 并发Worker数
// 返回: bool 是否解码成功, error Context取消错误
func decodeJPEGBaselinePipeline(ctx context.Context, data []byte, f *jpegDecFrame, mcuW, mcuH, mcuCols, totalMCUs int, dst []byte, stride int, outGray bool, workers int) (bool, error) {
	blocksPerMCU := 1
	if f.nComp == 3 {
		blocksPerMCU = f.comps[0].h*f.comps[0].v + 2
	} else if f.nComp == 4 {
		blocksPerMCU = f.comps[0].h*f.comps[0].v*2 + 2
	}
	numBatches := (totalMCUs + jpegDecPipeBatchMCUs - 1) / jpegDecPipeBatchMCUs
	idctWorkers := min(max(1, workers-1), numBatches)
	numSlots := min(max(idctWorkers*2, 4), numBatches)
	maxCoeffs := jpegDecPipeBatchMCUs * blocksPerMCU
	slots := make([]*jpegDecPipeSlot, numSlots)
	freeCh := make(chan *jpegDecPipeSlot, numSlots)
	workCh := make(chan *jpegDecPipeSlot, numSlots)
	for i := range numSlots {
		slots[i] = acquireJPEGDecPipeSlot(maxCoeffs)
		freeCh <- slots[i]
	}
	defer func() {
		for _, s := range slots {
			releaseJPEGDecPipeSlot(s)
		}
	}()
	var failed atomic.Bool
	var wg sync.WaitGroup
	wg.Add(idctWorkers)
	for range idctWorkers {
		go func() {
			defer wg.Done()
			work := jpegDecWorkPool.Get().(*jpegDecMCUWork)
			defer jpegDecWorkPool.Put(work)
			for slot := range workCh {
				if !failed.Load() {
					n := slot.nMCU
					for i := range n {
						idctAndWritePipeMCU(f, work, slot, &slot.mcus[i], dst, stride, outGray)
					}
				}
				freeCh <- slot
			}
		}()
	}
	br := jpegBitReader{data: data, pos: f.scanStart, end: len(data)}
	var prevDC [4]int32
	mx, my := 0, 0
	mcuRowW := mcuCols * mcuW
	var ctxErr error
	for mcuBase := 0; mcuBase < totalMCUs; mcuBase += jpegDecPipeBatchMCUs {
		if err := ctx.Err(); err != nil {
			ctxErr = err
			failed.Store(true)
			break
		}
		slot := <-freeCh
		batchN := min(jpegDecPipeBatchMCUs, totalMCUs-mcuBase)
		nCoeffs := 0
		ok := true
		for i := range batchN {
			m := &slot.mcus[i]
			m.mx = int32(mx)
			m.my = int32(my)
			if !decodeMCUToPipe(&br, f, &prevDC, slot, m, &nCoeffs) {
				ok = false
				break
			}
			mx += mcuW
			if mx == mcuRowW {
				mx = 0
				my += mcuH
			}
		}
		if !ok {
			failed.Store(true)
			break
		}
		slot.nMCU = batchN
		workCh <- slot
	}
	close(workCh)
	wg.Wait()
	if ctxErr != nil {
		return false, ctxErr
	}
	return !failed.Load(), nil
}

// decodeMCUToPipe 顺序执行单个MCU的熵解码与反量化并零拷贝写入流水线环形槽
// 入参: br 位流读取器, f 帧配置, prevDC 分量DC预测状态, slot 目标环形槽, m 目标MCU元数据, nCoeffs 已用系数块计数指针
// 返回: bool 是否解码成功
func decodeMCUToPipe(br *jpegBitReader, f *jpegDecFrame, prevDC *[4]int32, slot *jpegDecPipeSlot, m *jpegDecPipeMCU, nCoeffs *int) bool {
	if f.nComp == 1 {
		c0 := &f.comps[0]
		ci := *nCoeffs
		dc, rowNZ, dcOnly, dcVal := decodeJPEGBlock(br, &f.dcHuff[c0.dcTab], &f.acHuff[c0.acTab], &f.qt[c0.qtIdx], prevDC[0], &slot.coeffs[ci])
		if br.err {
			return false
		}
		prevDC[0] = dc
		if dcOnly {
			m.coeffIdx[0] = -1
			m.dcVal[0] = dcVal
		} else {
			m.coeffIdx[0] = int32(ci)
			m.rowNZ[0] = rowNZ
			*nCoeffs = ci + 1
		}
		return true
	}
	c0, c1, c2 := &f.comps[0], &f.comps[1], &f.comps[2]
	nY := c0.h * c0.v
	for bi := range nY {
		ci := *nCoeffs
		dc, rowNZ, dcOnly, dcVal := decodeJPEGBlock(br, &f.dcHuff[c0.dcTab], &f.acHuff[c0.acTab], &f.qt[c0.qtIdx], prevDC[0], &slot.coeffs[ci])
		if br.err {
			return false
		}
		prevDC[0] = dc
		if dcOnly {
			m.coeffIdx[bi] = -1
			m.dcVal[bi] = dcVal
		} else {
			m.coeffIdx[bi] = int32(ci)
			m.rowNZ[bi] = rowNZ
			*nCoeffs = ci + 1
		}
	}
	ci := *nCoeffs
	dcCb, cbRowNZ, cbDCOnly, cbVal := decodeJPEGBlock(br, &f.dcHuff[c1.dcTab], &f.acHuff[c1.acTab], &f.qt[c1.qtIdx], prevDC[1], &slot.coeffs[ci])
	if br.err {
		return false
	}
	prevDC[1] = dcCb
	if cbDCOnly {
		m.coeffIdx[4] = -1
		m.dcVal[4] = cbVal
	} else {
		m.coeffIdx[4] = int32(ci)
		m.rowNZ[4] = cbRowNZ
		*nCoeffs = ci + 1
	}
	ci = *nCoeffs
	dcCr, crRowNZ, crDCOnly, crVal := decodeJPEGBlock(br, &f.dcHuff[c2.dcTab], &f.acHuff[c2.acTab], &f.qt[c2.qtIdx], prevDC[2], &slot.coeffs[ci])
	if br.err {
		return false
	}
	prevDC[2] = dcCr
	if crDCOnly {
		m.coeffIdx[5] = -1
		m.dcVal[5] = crVal
	} else {
		m.coeffIdx[5] = int32(ci)
		m.rowNZ[5] = crRowNZ
		*nCoeffs = ci + 1
	}
	if f.nComp == 4 {
		c3 := &f.comps[3]
		for bi := range nY {
			ci = *nCoeffs
			dc, rowNZ, dcOnly, dcVal := decodeJPEGBlock(br, &f.dcHuff[c3.dcTab], &f.acHuff[c3.acTab], &f.qt[c3.qtIdx], prevDC[3], &slot.coeffs[ci])
			if br.err {
				return false
			}
			prevDC[3] = dc
			if dcOnly {
				m.coeffIdx[6+bi] = -1
				m.dcVal[6+bi] = dcVal
			} else {
				m.coeffIdx[6+bi] = int32(ci)
				m.rowNZ[6+bi] = rowNZ
				*nCoeffs = ci + 1
			}
		}
	}
	return true
}

// idctAndWritePipeMCU 在并发消费Worker中对流水线槽内单个MCU执行IDCT、色彩转换并无锁直写目标缓冲
// 入参: f 帧配置, work 复用工作区, slot 环形槽, m MCU元数据, dst 目标缓冲, stride 行跨度, outGray 是否输出Gray8
func idctAndWritePipeMCU(f *jpegDecFrame, work *jpegDecMCUWork, slot *jpegDecPipeSlot, m *jpegDecPipeMCU, dst []byte, stride int, outGray bool) {
	mx, my := int(m.mx), int(m.my)
	if f.nComp == 1 {
		if m.coeffIdx[0] < 0 {
			writeUniformGrayMCU8x8(dst, stride, f.width, f.height, mx, my, m.dcVal[0], outGray)
			return
		}
		jpegIDCTLLM(&slot.coeffs[m.coeffIdx[0]], &work.ws, m.rowNZ[0], &work.yBlk[0])
		writeGrayMCU8x8(dst, stride, f.width, f.height, mx, my, &work.yBlk[0], outGray)
		return
	}
	c0 := &f.comps[0]
	nY := c0.h * c0.v
	allYDC := true
	for bi := range nY {
		if idx := m.coeffIdx[bi]; idx < 0 {
			fillBlockU8(&work.yBlk[bi], m.dcVal[bi])
		} else {
			allYDC = false
			jpegIDCTLLM(&slot.coeffs[idx], &work.ws, m.rowNZ[bi], &work.yBlk[bi])
		}
	}
	cbDCOnly := m.coeffIdx[4] < 0
	if !cbDCOnly {
		jpegIDCTLLM(&slot.coeffs[m.coeffIdx[4]], &work.ws, m.rowNZ[4], &work.cbBlk)
	}
	crDCOnly := m.coeffIdx[5] < 0
	if !crDCOnly {
		jpegIDCTLLM(&slot.coeffs[m.coeffIdx[5]], &work.ws, m.rowNZ[5], &work.crBlk)
	}
	if f.nComp == 4 {
		allKDC := true
		for bi := range nY {
			if idx := m.coeffIdx[6+bi]; idx < 0 {
				fillBlockU8(&work.kBlk[bi], m.dcVal[6+bi])
			} else {
				allKDC = false
				jpegIDCTLLM(&slot.coeffs[idx], &work.ws, m.rowNZ[6+bi], &work.kBlk[bi])
			}
		}
		if allYDC && cbDCOnly && crDCOnly && allKDC {
			same := true
			for bi := 1; bi < nY; bi++ {
				if m.dcVal[bi] != m.dcVal[0] || m.dcVal[6+bi] != m.dcVal[6] {
					same = false
					break
				}
			}
			if same {
				cbVal, crVal := m.dcVal[4], m.dcVal[5]
				var px uint32
				if f.colorMode == jpegModeCMYK {
					px = uint32(255-m.dcVal[0]) | uint32(255-cbVal)<<8 | uint32(255-crVal)<<16 | uint32(255-m.dcVal[6])<<24
				} else {
					px = (ycbcrPixelPack(m.dcVal[0], ycbcrCrToR[crVal], ycbcrCbToG[cbVal]+ycbcrCrToG[crVal], ycbcrCbToB[cbVal]) & 0x00FFFFFF) | uint32(255-m.dcVal[6])<<24
				}
				writeUniformColorMCU(dst, stride, f.width, f.height, mx, my, c0.h*8, c0.v*8, px)
				return
			}
		}
		if cbDCOnly {
			fillBlockU8(&work.cbBlk, m.dcVal[4])
		}
		if crDCOnly {
			fillBlockU8(&work.crBlk, m.dcVal[5])
		}
		if f.colorMode == jpegModeCMYK {
			writeCMYKMCUToBytes(dst, stride, f.width, f.height, mx, my, c0.h, c0.v, &work.yBlk, &work.cbBlk, &work.crBlk, &work.kBlk)
			return
		}
		writeYCCKMCUToCMYK(dst, stride, f.width, f.height, mx, my, c0.h, c0.v, &work.yBlk, &work.cbBlk, &work.crBlk, &work.kBlk)
		return
	}
	if allYDC && cbDCOnly && crDCOnly {
		sameY := true
		for bi := 1; bi < nY; bi++ {
			if m.dcVal[bi] != m.dcVal[0] {
				sameY = false
				break
			}
		}
		if sameY {
			cbVal, crVal := m.dcVal[4], m.dcVal[5]
			var px uint32
			if f.colorMode == jpegModeRGB {
				px = uint32(m.dcVal[0]) | uint32(cbVal)<<8 | uint32(crVal)<<16 | 0xFF000000
			} else {
				px = ycbcrPixelPack(m.dcVal[0], ycbcrCrToR[crVal], ycbcrCbToG[cbVal]+ycbcrCrToG[crVal], ycbcrCbToB[cbVal])
			}
			writeUniformColorMCU(dst, stride, f.width, f.height, mx, my, c0.h*8, c0.v*8, px)
			return
		}
	}
	if cbDCOnly {
		fillBlockU8(&work.cbBlk, m.dcVal[4])
	}
	if crDCOnly {
		fillBlockU8(&work.crBlk, m.dcVal[5])
	}
	if f.colorMode == jpegModeRGB {
		writeRGBMCUToRGBA8(dst, stride, f.width, f.height, mx, my, c0.h, c0.v, &work.yBlk, &work.cbBlk, &work.crBlk)
		return
	}
	switch {
	case c0.h == 2 && c0.v == 2:
		writeMCU420ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk, &work.cbBlk, &work.crBlk)
	case c0.h == 2 && c0.v == 1:
		writeMCU422ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk, &work.cbBlk, &work.crBlk)
	case c0.h == 1 && c0.v == 2:
		writeMCU440ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk, &work.cbBlk, &work.crBlk)
	default:
		writeMCU444ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk[0], &work.cbBlk, &work.crBlk)
	}
}

// decodeJPEGRSTParallel 多核并发解码带DRI复位标记的独立MCU区间并无锁直写目标像素缓冲
// 入参: ctx 取消Context, data JPEG字节流, f 帧配置, spans 独立RST区间列表, mcuW/mcuH/mcuCols/totalMCUs MCU几何参数, dst 目标缓冲, stride 行跨度, outGray 是否输出Gray8, workers 并发Worker数
// 返回: bool 是否全部区间解码成功, error Context取消错误
func decodeJPEGRSTParallel(ctx context.Context, data []byte, f *jpegDecFrame, spans []jpegRSTSpan, mcuW, mcuH, mcuCols, totalMCUs int, dst []byte, stride int, outGray bool, workers int) (bool, error) {
	var nextIdx atomic.Int32
	var failed atomic.Bool
	var ctxErrMu sync.Mutex
	var ctxErr error
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			work := jpegDecWorkPool.Get().(*jpegDecMCUWork)
			defer jpegDecWorkPool.Put(work)
			for {
				if failed.Load() {
					return
				}
				iv := int(nextIdx.Add(1) - 1)
				if iv >= len(spans) {
					return
				}
				if err := ctx.Err(); err != nil {
					ctxErrMu.Lock()
					if ctxErr == nil {
						ctxErr = err
					}
					ctxErrMu.Unlock()
					failed.Store(true)
					return
				}
				sp := spans[iv]
				br := jpegBitReader{data: data, pos: sp.start, end: sp.end}
				var prevDC [4]int32
				mStart := iv * f.ri
				mEnd := min(mStart+f.ri, totalMCUs)
				mx := (mStart % mcuCols) * mcuW
				my := (mStart / mcuCols) * mcuH
				mcuRowW := mcuCols * mcuW
				for mcuIdx := mStart; mcuIdx < mEnd; mcuIdx++ {
					if !decodeAndWriteMCU(&br, f, work, &prevDC, dst, stride, mx, my, outGray) {
						failed.Store(true)
						return
					}
					mx += mcuW
					if mx == mcuRowW {
						mx = 0
						my += mcuH
					}
				}
			}
		}()
	}
	wg.Wait()
	if ctxErr != nil {
		return false, ctxErr
	}
	return !failed.Load(), nil
}

// decodeAndWriteMCU 解码单个MCU（含纯DC快路径与IDCT）并按色彩空间与子采样格式直写Gray8、RGBA8或CMYK目标区域
// 入参: br 位流读取器, f 帧配置, work 复用工作块, prevDC 分量DC预测状态, dst 目标像素缓冲, stride 行跨度, mx/my MCU左上像素坐标, outGray 是否输出单字节Gray8
// 返回: bool 是否解码无误
func decodeAndWriteMCU(br *jpegBitReader, f *jpegDecFrame, work *jpegDecMCUWork, prevDC *[4]int32, dst []byte, stride, mx, my int, outGray bool) bool {
	if f.nComp == 1 {
		c0 := &f.comps[0]
		dc, rowNZ, dcOnly, dcVal := decodeJPEGBlock(br, &f.dcHuff[c0.dcTab], &f.acHuff[c0.acTab], &f.qt[c0.qtIdx], prevDC[0], &work.coeff)
		if br.err {
			return false
		}
		prevDC[0] = dc
		if dcOnly {
			writeUniformGrayMCU8x8(dst, stride, f.width, f.height, mx, my, dcVal, outGray)
			return true
		}
		jpegIDCTLLM(&work.coeff, &work.ws, rowNZ, &work.yBlk[0])
		writeGrayMCU8x8(dst, stride, f.width, f.height, mx, my, &work.yBlk[0], outGray)
		return true
	}
	c0, c1, c2 := &f.comps[0], &f.comps[1], &f.comps[2]
	nY := c0.h * c0.v
	allYDC := true
	var yDCVal [4]uint8
	for bi := range nY {
		dc, rowNZ, dcOnly, dcVal := decodeJPEGBlock(br, &f.dcHuff[c0.dcTab], &f.acHuff[c0.acTab], &f.qt[c0.qtIdx], prevDC[0], &work.coeff)
		if br.err {
			return false
		}
		prevDC[0] = dc
		if dcOnly {
			yDCVal[bi] = dcVal
			fillBlockU8(&work.yBlk[bi], dcVal)
		} else {
			allYDC = false
			jpegIDCTLLM(&work.coeff, &work.ws, rowNZ, &work.yBlk[bi])
		}
	}
	dcCb, cbRowNZ, cbDCOnly, cbVal := decodeJPEGBlock(br, &f.dcHuff[c1.dcTab], &f.acHuff[c1.acTab], &f.qt[c1.qtIdx], prevDC[1], &work.coeff)
	if br.err {
		return false
	}
	prevDC[1] = dcCb
	if !cbDCOnly {
		jpegIDCTLLM(&work.coeff, &work.ws, cbRowNZ, &work.cbBlk)
	}
	dcCr, crRowNZ, crDCOnly, crVal := decodeJPEGBlock(br, &f.dcHuff[c2.dcTab], &f.acHuff[c2.acTab], &f.qt[c2.qtIdx], prevDC[2], &work.coeff)
	if br.err {
		return false
	}
	prevDC[2] = dcCr
	if !crDCOnly {
		jpegIDCTLLM(&work.coeff, &work.ws, crRowNZ, &work.crBlk)
	}
	if f.nComp == 4 {
		c3 := &f.comps[3]
		allKDC := true
		var kDCVal [4]uint8
		for bi := range nY {
			dc, rowNZ, dcOnly, dcVal := decodeJPEGBlock(br, &f.dcHuff[c3.dcTab], &f.acHuff[c3.acTab], &f.qt[c3.qtIdx], prevDC[3], &work.coeff)
			if br.err {
				return false
			}
			prevDC[3] = dc
			if dcOnly {
				kDCVal[bi] = dcVal
				fillBlockU8(&work.kBlk[bi], dcVal)
			} else {
				allKDC = false
				jpegIDCTLLM(&work.coeff, &work.ws, rowNZ, &work.kBlk[bi])
			}
		}
		if allYDC && cbDCOnly && crDCOnly && allKDC {
			same := true
			for bi := 1; bi < nY; bi++ {
				if yDCVal[bi] != yDCVal[0] || kDCVal[bi] != kDCVal[0] {
					same = false
					break
				}
			}
			if same {
				var px uint32
				if f.colorMode == jpegModeCMYK {
					px = uint32(255-yDCVal[0]) | uint32(255-cbVal)<<8 | uint32(255-crVal)<<16 | uint32(255-kDCVal[0])<<24
				} else {
					px = (ycbcrPixelPack(yDCVal[0], ycbcrCrToR[crVal], ycbcrCbToG[cbVal]+ycbcrCrToG[crVal], ycbcrCbToB[cbVal]) & 0x00FFFFFF) | uint32(255-kDCVal[0])<<24
				}
				writeUniformColorMCU(dst, stride, f.width, f.height, mx, my, c0.h*8, c0.v*8, px)
				return true
			}
		}
		if cbDCOnly {
			fillBlockU8(&work.cbBlk, cbVal)
		}
		if crDCOnly {
			fillBlockU8(&work.crBlk, crVal)
		}
		if f.colorMode == jpegModeCMYK {
			writeCMYKMCUToBytes(dst, stride, f.width, f.height, mx, my, c0.h, c0.v, &work.yBlk, &work.cbBlk, &work.crBlk, &work.kBlk)
			return true
		}
		writeYCCKMCUToCMYK(dst, stride, f.width, f.height, mx, my, c0.h, c0.v, &work.yBlk, &work.cbBlk, &work.crBlk, &work.kBlk)
		return true
	}
	if allYDC && cbDCOnly && crDCOnly {
		sameY := true
		for bi := 1; bi < nY; bi++ {
			if yDCVal[bi] != yDCVal[0] {
				sameY = false
				break
			}
		}
		if sameY {
			var px uint32
			if f.colorMode == jpegModeRGB {
				px = uint32(yDCVal[0]) | uint32(cbVal)<<8 | uint32(crVal)<<16 | 0xFF000000
			} else {
				px = ycbcrPixelPack(yDCVal[0], ycbcrCrToR[crVal], ycbcrCbToG[cbVal]+ycbcrCrToG[crVal], ycbcrCbToB[cbVal])
			}
			writeUniformColorMCU(dst, stride, f.width, f.height, mx, my, c0.h*8, c0.v*8, px)
			return true
		}
	}
	if cbDCOnly {
		fillBlockU8(&work.cbBlk, cbVal)
	}
	if crDCOnly {
		fillBlockU8(&work.crBlk, crVal)
	}
	if f.colorMode == jpegModeRGB {
		writeRGBMCUToRGBA8(dst, stride, f.width, f.height, mx, my, c0.h, c0.v, &work.yBlk, &work.cbBlk, &work.crBlk)
		return true
	}
	switch {
	case c0.h == 2 && c0.v == 2:
		writeMCU420ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk, &work.cbBlk, &work.crBlk)
	case c0.h == 2 && c0.v == 1:
		writeMCU422ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk, &work.cbBlk, &work.crBlk)
	case c0.h == 1 && c0.v == 2:
		writeMCU440ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk, &work.cbBlk, &work.crBlk)
	default:
		writeMCU444ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk[0], &work.cbBlk, &work.crBlk)
	}
	return true
}

// writeUniformGrayMCU8x8 将纯DC灰度8x8块按uint64批量铺入Gray8或RGBA8目标区域
// 入参: dst 目标缓冲, stride 行跨度, w/h 图像宽高, mx/my 块坐标, v 灰度值, outGray 是否单字节Gray8
func writeUniformGrayMCU8x8(dst []byte, stride, w, h, mx, my int, v uint8, outGray bool) {
	maxY := min(8, h-my)
	maxX := min(8, w-mx)
	if outGray {
		if maxX == 8 {
			w8 := uint64(v) * 0x0101010101010101
			for y := range maxY {
				binary.LittleEndian.PutUint64(dst[(my+y)*stride+mx:], w8)
			}
			return
		}
		for y := range maxY {
			row := dst[(my+y)*stride+mx : (my+y)*stride+mx+maxX]
			for x := range maxX {
				row[x] = v
			}
		}
		return
	}
	px := uint32(v)*0x010101 | 0xFF000000
	writeUniformColorMCU(dst, stride, w, h, mx, my, 8, 8, px)
}

// writeUniformColorMCU 将纯色打包RGBA8像素批量写入目标MCU矩形
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, mcuW/mcuH MCU宽高, px 打包RGBA8像素
func writeUniformColorMCU(dst []byte, stride, w, h, mx, my, mcuW, mcuH int, px uint32) {
	maxY := min(mcuH, h-my)
	maxX := min(mcuW, w-mx)
	pair := uint64(px) | uint64(px)<<32
	for y := range maxY {
		row := dst[(my+y)*stride+mx*4:]
		x := 0
		for ; x+2 <= maxX; x += 2 {
			binary.LittleEndian.PutUint64(row[x*4:], pair)
		}
		if x < maxX {
			binary.LittleEndian.PutUint32(row[x*4:], px)
		}
	}
}

// writeGrayMCU8x8 将8x8灰度块写入Gray8或RGBA8目标缓冲
// 入参: dst 目标缓冲, stride 行跨度, w/h 图像宽高, mx/my 块坐标, blk 灰度8x8块, outGray 是否单字节Gray8
func writeGrayMCU8x8(dst []byte, stride, w, h, mx, my int, blk *[64]uint8, outGray bool) {
	maxY := min(8, h-my)
	maxX := min(8, w-mx)
	if outGray {
		if maxX == 8 {
			for y := range maxY {
				copy(dst[(my+y)*stride+mx:(my+y)*stride+mx+8], blk[y*8:y*8+8])
			}
			return
		}
		for y := range maxY {
			copy(dst[(my+y)*stride+mx:(my+y)*stride+mx+maxX], blk[y*8:y*8+maxX])
		}
		return
	}
	if maxX == 8 {
		for y := range maxY {
			s := blk[y*8 : y*8+8]
			d := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+8)*4]
			p0 := uint32(s[0])*0x010101 | 0xFF000000
			p1 := uint32(s[1])*0x010101 | 0xFF000000
			p2 := uint32(s[2])*0x010101 | 0xFF000000
			p3 := uint32(s[3])*0x010101 | 0xFF000000
			p4 := uint32(s[4])*0x010101 | 0xFF000000
			p5 := uint32(s[5])*0x010101 | 0xFF000000
			p6 := uint32(s[6])*0x010101 | 0xFF000000
			p7 := uint32(s[7])*0x010101 | 0xFF000000
			binary.LittleEndian.PutUint64(d[0:], uint64(p0)|uint64(p1)<<32)
			binary.LittleEndian.PutUint64(d[8:], uint64(p2)|uint64(p3)<<32)
			binary.LittleEndian.PutUint64(d[16:], uint64(p4)|uint64(p5)<<32)
			binary.LittleEndian.PutUint64(d[24:], uint64(p6)|uint64(p7)<<32)
		}
		return
	}
	for y := range maxY {
		s := blk[y*8:]
		d := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			binary.LittleEndian.PutUint32(d[x*4:], uint32(s[x])*0x010101|0xFF000000)
		}
	}
}

// writeMCU420ToRGBA8 将4:2:0的16x16 MCU按2x2色度共享通过AVX2/NEON或查表高速直出不透明RGBA8
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, yBlk 四个8x8亮度块, cbBlk/crBlk 8x8色度块
func writeMCU420ToRGBA8(dst []byte, stride, w, h, mx, my int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8) {
	if mx+16 <= w && my+16 <= h {
		if simdHasAVX2 || simdHasNEON {
			simdJPEGMCU420ToRGBA(dst[my*stride+mx*4:], stride, yBlk, cbBlk, crBlk)
			return
		}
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
			cbRow := cbBlk[cy*8 : cy*8+8]
			crRow := crBlk[cy*8 : cy*8+8]
			d0 := dst[(my+cy*2)*stride+mx*4 : (my+cy*2)*stride+(mx+16)*4]
			d1 := dst[(my+cy*2+1)*stride+mx*4 : (my+cy*2+1)*stride+(mx+16)*4]
			for cx := range 4 {
				cb, cr := cbRow[cx], crRow[cx]
				crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
				lx := cx * 2
				do := cx * 8
				p00 := ycbcrPixelPack(yl0[lx], crR, cbcrG, cbB)
				p01 := ycbcrPixelPack(yl0[lx+1], crR, cbcrG, cbB)
				p10 := ycbcrPixelPack(yl1[lx], crR, cbcrG, cbB)
				p11 := ycbcrPixelPack(yl1[lx+1], crR, cbcrG, cbB)
				binary.LittleEndian.PutUint64(d0[do:], uint64(p00)|uint64(p01)<<32)
				binary.LittleEndian.PutUint64(d1[do:], uint64(p10)|uint64(p11)<<32)
			}
			for cx := range 4 {
				cb, cr := cbRow[cx+4], crRow[cx+4]
				crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
				lx := cx * 2
				do := 32 + cx*8
				p00 := ycbcrPixelPack(yr0[lx], crR, cbcrG, cbB)
				p01 := ycbcrPixelPack(yr0[lx+1], crR, cbcrG, cbB)
				p10 := ycbcrPixelPack(yr1[lx], crR, cbcrG, cbB)
				p11 := ycbcrPixelPack(yr1[lx+1], crR, cbcrG, cbB)
				binary.LittleEndian.PutUint64(d0[do:], uint64(p00)|uint64(p01)<<32)
				binary.LittleEndian.PutUint64(d1[do:], uint64(p10)|uint64(p11)<<32)
			}
		}
		return
	}
	maxY := min(16, h-my)
	maxX := min(16, w-mx)
	if maxX == 16 && (simdHasAVX2 || simdHasNEON) {
		var y0, y1 [16]byte
		y := 0
		for ; y+2 <= maxY; y += 2 {
			cy := y >> 1
			ySub := (cy >> 2) * 2
			yRowInBlk := (cy & 3) * 16
			copy(y0[:8], yBlk[ySub][yRowInBlk:yRowInBlk+8])
			copy(y0[8:], yBlk[ySub+1][yRowInBlk:yRowInBlk+8])
			copy(y1[:8], yBlk[ySub][yRowInBlk+8:yRowInBlk+16])
			copy(y1[8:], yBlk[ySub+1][yRowInBlk+8:yRowInBlk+16])
			cbRow := cbBlk[cy*8 : cy*8+8]
			crRow := crBlk[cy*8 : cy*8+8]
			d0 := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+16)*4]
			d1 := dst[(my+y+1)*stride+mx*4 : (my+y+1)*stride+(mx+16)*4]
			simdYCbCr420DualRowToRGBA(d0, d1, y0[:], y1[:], cbRow, crRow, 8)
		}
		if y < maxY {
			cy := y >> 1
			ySub := (cy >> 2) * 2
			yRowInBlk := (cy & 3) * 16
			copy(y0[:8], yBlk[ySub][yRowInBlk:yRowInBlk+8])
			copy(y0[8:], yBlk[ySub+1][yRowInBlk:yRowInBlk+8])
			cbRow := cbBlk[cy*8 : cy*8+8]
			crRow := crBlk[cy*8 : cy*8+8]
			d0 := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+16)*4]
			simdYCbCr42xRowToRGBA(d0, y0[:], cbRow, crRow, 8)
		}
		return
	}
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	for y := range maxY {
		cy := y >> 1
		ySubRow := (y >> 3) * 2
		yOff := (y & 7) * 8
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			bi := ySubRow + (x >> 3)
			ci := cy*8 + (x >> 1)
			cb, cr := cbBlk[ci], crBlk[ci]
			yv := yBlk[bi][yOff+(x&7)]
			binary.LittleEndian.PutUint32(dRow[x*4:], ycbcrPixelPack(yv, crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		}
	}
}

// writeMCU422ToRGBA8 将4:2:2的16x8 MCU按2x1色度共享优先经AVX2/NEON行核或查表高速直出不透明RGBA8
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, yBlk 两个8x8亮度块, cbBlk/crBlk 8x8色度块
func writeMCU422ToRGBA8(dst []byte, stride, w, h, mx, my int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8) {
	maxY := min(8, h-my)
	if mx+16 <= w && (simdHasAVX2 || simdHasNEON) {
		var yRow [16]byte
		for y := range maxY {
			off := y * 8
			binary.LittleEndian.PutUint64(yRow[0:], binary.LittleEndian.Uint64(yBlk[0][off:]))
			binary.LittleEndian.PutUint64(yRow[8:], binary.LittleEndian.Uint64(yBlk[1][off:]))
			simdYCbCr42xRowToRGBA(dst[(my+y)*stride+mx*4:], yRow[:], cbBlk[off:off+8], crBlk[off:off+8], 8)
		}
		return
	}
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	if mx+16 <= w && my+8 <= h {
		for y := range 8 {
			yl := yBlk[0][y*8 : y*8+8]
			yr := yBlk[1][y*8 : y*8+8]
			cbRow := cbBlk[y*8 : y*8+8]
			crRow := crBlk[y*8 : y*8+8]
			dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+16)*4]
			for cx := range 4 {
				cb, cr := cbRow[cx], crRow[cx]
				crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
				lx := cx * 2
				p0 := ycbcrPixelPack(yl[lx], crR, cbcrG, cbB)
				p1 := ycbcrPixelPack(yl[lx+1], crR, cbcrG, cbB)
				binary.LittleEndian.PutUint64(dRow[cx*8:], uint64(p0)|uint64(p1)<<32)
			}
			for cx := range 4 {
				cb, cr := cbRow[cx+4], crRow[cx+4]
				crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
				lx := cx * 2
				p0 := ycbcrPixelPack(yr[lx], crR, cbcrG, cbB)
				p1 := ycbcrPixelPack(yr[lx+1], crR, cbcrG, cbB)
				binary.LittleEndian.PutUint64(dRow[32+cx*8:], uint64(p0)|uint64(p1)<<32)
			}
		}
		return
	}
	maxX := min(16, w-mx)
	for y := range maxY {
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			ci := y*8 + (x >> 1)
			cb, cr := cbBlk[ci], crBlk[ci]
			yv := yBlk[x>>3][y*8+(x&7)]
			binary.LittleEndian.PutUint32(dRow[x*4:], ycbcrPixelPack(yv, crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		}
	}
}

// writeMCU440ToRGBA8 将4:4:0的8x16 MCU按1x2色度共享优先经AVX2/NEON行核或查表高速直出不透明RGBA8
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, yBlk 两个8x8亮度块, cbBlk/crBlk 8x8色度块
func writeMCU440ToRGBA8(dst []byte, stride, w, h, mx, my int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8) {
	maxY := min(16, h-my)
	if mx+8 <= w && (simdHasAVX2 || simdHasNEON) {
		y := 0
		for ; y+2 <= maxY; y += 2 {
			cy := y >> 1
			bi := cy >> 2
			rOff := (cy & 3) * 16
			cbRow := cbBlk[cy*8 : cy*8+8]
			crRow := crBlk[cy*8 : cy*8+8]
			simdYCbCr444RowToRGBA(dst[(my+y)*stride+mx*4:], yBlk[bi][rOff:rOff+8], cbRow, crRow, 8)
			simdYCbCr444RowToRGBA(dst[(my+y+1)*stride+mx*4:], yBlk[bi][rOff+8:rOff+16], cbRow, crRow, 8)
		}
		if y < maxY {
			cy := y >> 1
			bi := cy >> 2
			rOff := (cy & 3) * 16
			simdYCbCr444RowToRGBA(dst[(my+y)*stride+mx*4:], yBlk[bi][rOff:rOff+8], cbBlk[cy*8:cy*8+8], crBlk[cy*8:cy*8+8], 8)
		}
		return
	}
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	if mx+8 <= w && my+16 <= h {
		for cy := range 8 {
			bi := cy >> 2
			rOff := (cy & 3) * 16
			y0 := yBlk[bi][rOff : rOff+8]
			y1 := yBlk[bi][rOff+8 : rOff+16]
			cbRow := cbBlk[cy*8 : cy*8+8]
			crRow := crBlk[cy*8 : cy*8+8]
			d0 := dst[(my+cy*2)*stride+mx*4 : (my+cy*2)*stride+(mx+8)*4]
			d1 := dst[(my+cy*2+1)*stride+mx*4 : (my+cy*2+1)*stride+(mx+8)*4]
			for x := 0; x < 8; x += 2 {
				cb0, cr0 := cbRow[x], crRow[x]
				crR0, cbcrG0, cbB0 := crRTab[cr0], cbGTab[cb0]+crGTab[cr0], cbBTab[cb0]
				cb1, cr1 := cbRow[x+1], crRow[x+1]
				crR1, cbcrG1, cbB1 := crRTab[cr1], cbGTab[cb1]+crGTab[cr1], cbBTab[cb1]
				p00 := ycbcrPixelPack(y0[x], crR0, cbcrG0, cbB0)
				p01 := ycbcrPixelPack(y0[x+1], crR1, cbcrG1, cbB1)
				p10 := ycbcrPixelPack(y1[x], crR0, cbcrG0, cbB0)
				p11 := ycbcrPixelPack(y1[x+1], crR1, cbcrG1, cbB1)
				binary.LittleEndian.PutUint64(d0[x*4:], uint64(p00)|uint64(p01)<<32)
				binary.LittleEndian.PutUint64(d1[x*4:], uint64(p10)|uint64(p11)<<32)
			}
		}
		return
	}
	maxX := min(8, w-mx)
	for y := range maxY {
		bi := y >> 3
		yOff := (y & 7) * 8
		cOff := (y >> 1) * 8
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			cb, cr := cbBlk[cOff+x], crBlk[cOff+x]
			yv := yBlk[bi][yOff+x]
			binary.LittleEndian.PutUint32(dRow[x*4:], ycbcrPixelPack(yv, crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		}
	}
}

// writeMCU444ToRGBA8 将4:4:4的8x8 MCU优先经AVX2/NEON行核或查表高速直出不透明RGBA8
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, yBlk/cbBlk/crBlk 8x8分量块
func writeMCU444ToRGBA8(dst []byte, stride, w, h, mx, my int, yBlk, cbBlk, crBlk *[64]uint8) {
	maxY := min(8, h-my)
	if mx+8 <= w && (simdHasAVX2 || simdHasNEON) {
		for y := range maxY {
			off := y * 8
			simdYCbCr444RowToRGBA(dst[(my+y)*stride+mx*4:], yBlk[off:off+8], cbBlk[off:off+8], crBlk[off:off+8], 8)
		}
		return
	}
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	if mx+8 <= w && my+8 <= h {
		for y := range 8 {
			off := y * 8
			yr := yBlk[off : off+8]
			cbr := cbBlk[off : off+8]
			crr := crBlk[off : off+8]
			dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+8)*4]
			for x := 0; x < 8; x += 2 {
				cb0, cr0 := cbr[x], crr[x]
				cb1, cr1 := cbr[x+1], crr[x+1]
				p0 := ycbcrPixelPack(yr[x], crRTab[cr0], cbGTab[cb0]+crGTab[cr0], cbBTab[cb0])
				p1 := ycbcrPixelPack(yr[x+1], crRTab[cr1], cbGTab[cb1]+crGTab[cr1], cbBTab[cb1])
				binary.LittleEndian.PutUint64(dRow[x*4:], uint64(p0)|uint64(p1)<<32)
			}
		}
		return
	}
	maxX := min(8, w-mx)
	for y := range maxY {
		off := y * 8
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			cb, cr := cbBlk[off+x], crBlk[off+x]
			binary.LittleEndian.PutUint32(dRow[x*4:], ycbcrPixelPack(yBlk[off+x], crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		}
	}
}

// writeRGBMCUToRGBA8 将3通道RGB Baseline MCU按采样因子直接打包输出不透明RGBA8像素
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, h0/v0 首分量采样因子, rBlk 红通道块组, gBlk/bBlk 绿蓝通道块
func writeRGBMCUToRGBA8(dst []byte, stride, w, h, mx, my, h0, v0 int, rBlk *[4][64]uint8, gBlk, bBlk *[64]uint8) {
	mcuW, mcuH := h0*8, v0*8
	if h0 == 1 && v0 == 1 && mx+8 <= w && my+8 <= h {
		for y := range 8 {
			off := y * 8
			rr, gr, br := rBlk[0][off:off+8], gBlk[off:off+8], bBlk[off:off+8]
			dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+8)*4]
			for x := 0; x < 8; x += 2 {
				p0 := uint32(rr[x]) | uint32(gr[x])<<8 | uint32(br[x])<<16 | 0xFF000000
				p1 := uint32(rr[x+1]) | uint32(gr[x+1])<<8 | uint32(br[x+1])<<16 | 0xFF000000
				binary.LittleEndian.PutUint64(dRow[x*4:], uint64(p0)|uint64(p1)<<32)
			}
		}
		return
	}
	maxY := min(mcuH, h-my)
	maxX := min(mcuW, w-mx)
	sxShift := uint(h0 - 1)
	syShift := uint(v0 - 1)
	for y := range maxY {
		biRow := (y >> 3) * h0
		yOff := (y & 7) * 8
		cRow := (y >> syShift) * 8
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			bi := biRow + (x >> 3)
			ci := cRow + (x >> sxShift)
			px := uint32(rBlk[bi][yOff+(x&7)]) | uint32(gBlk[ci])<<8 | uint32(bBlk[ci])<<16 | 0xFF000000
			binary.LittleEndian.PutUint32(dRow[x*4:], px)
		}
	}
}

// writeCMYKMCUToBytes 将Adobe transform=0的4通道CMYK MCU按标准反相语义直出CMYK字节流
// 入参: dst 目标CMYK缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, h0/v0 首末分量采样因子, cBlk/mBlk/yBlk/kBlk 分量块
func writeCMYKMCUToBytes(dst []byte, stride, w, h, mx, my, h0, v0 int, cBlk *[4][64]uint8, mBlk, yBlk *[64]uint8, kBlk *[4][64]uint8) {
	mcuW, mcuH := h0*8, v0*8
	if h0 == 1 && v0 == 1 && mx+8 <= w && my+8 <= h {
		for y := range 8 {
			off := y * 8
			cr, mr, yr, kr := cBlk[0][off:off+8], mBlk[off:off+8], yBlk[off:off+8], kBlk[0][off:off+8]
			dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+8)*4]
			for x := 0; x < 8; x += 2 {
				p0 := ^(uint32(cr[x]) | uint32(mr[x])<<8 | uint32(yr[x])<<16 | uint32(kr[x])<<24)
				p1 := ^(uint32(cr[x+1]) | uint32(mr[x+1])<<8 | uint32(yr[x+1])<<16 | uint32(kr[x+1])<<24)
				binary.LittleEndian.PutUint64(dRow[x*4:], uint64(p0)|uint64(p1)<<32)
			}
		}
		return
	}
	if h0 == 2 && v0 == 2 && mx+16 <= w && my+16 <= h {
		for cy := range 8 {
			sub := (cy >> 2) * 2
			rOff := (cy & 3) * 16
			cl0, cl1 := cBlk[sub][rOff:rOff+8], cBlk[sub][rOff+8:rOff+16]
			cr0, cr1 := cBlk[sub+1][rOff:rOff+8], cBlk[sub+1][rOff+8:rOff+16]
			kl0, kl1 := kBlk[sub][rOff:rOff+8], kBlk[sub][rOff+8:rOff+16]
			kr0, kr1 := kBlk[sub+1][rOff:rOff+8], kBlk[sub+1][rOff+8:rOff+16]
			mRow, yRow := mBlk[cy*8:cy*8+8], yBlk[cy*8:cy*8+8]
			d0 := dst[(my+cy*2)*stride+mx*4 : (my+cy*2)*stride+(mx+16)*4]
			d1 := dst[(my+cy*2+1)*stride+mx*4 : (my+cy*2+1)*stride+(mx+16)*4]
			for cx := range 4 {
				myPart := uint32(mRow[cx])<<8 | uint32(yRow[cx])<<16
				lx, do := cx*2, cx*8
				p00 := ^(uint32(cl0[lx]) | myPart | uint32(kl0[lx])<<24)
				p01 := ^(uint32(cl0[lx+1]) | myPart | uint32(kl0[lx+1])<<24)
				p10 := ^(uint32(cl1[lx]) | myPart | uint32(kl1[lx])<<24)
				p11 := ^(uint32(cl1[lx+1]) | myPart | uint32(kl1[lx+1])<<24)
				binary.LittleEndian.PutUint64(d0[do:], uint64(p00)|uint64(p01)<<32)
				binary.LittleEndian.PutUint64(d1[do:], uint64(p10)|uint64(p11)<<32)
			}
			for cx := range 4 {
				myPart := uint32(mRow[cx+4])<<8 | uint32(yRow[cx+4])<<16
				lx, do := cx*2, 32+cx*8
				p00 := ^(uint32(cr0[lx]) | myPart | uint32(kr0[lx])<<24)
				p01 := ^(uint32(cr0[lx+1]) | myPart | uint32(kr0[lx+1])<<24)
				p10 := ^(uint32(cr1[lx]) | myPart | uint32(kr1[lx])<<24)
				p11 := ^(uint32(cr1[lx+1]) | myPart | uint32(kr1[lx+1])<<24)
				binary.LittleEndian.PutUint64(d0[do:], uint64(p00)|uint64(p01)<<32)
				binary.LittleEndian.PutUint64(d1[do:], uint64(p10)|uint64(p11)<<32)
			}
		}
		return
	}
	maxY := min(mcuH, h-my)
	maxX := min(mcuW, w-mx)
	sxShift := uint(h0 - 1)
	syShift := uint(v0 - 1)
	for y := range maxY {
		biRow := (y >> 3) * h0
		yOff := (y & 7) * 8
		cRow := (y >> syShift) * 8
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			bi := biRow + (x >> 3)
			ci := cRow + (x >> sxShift)
			px := ^(uint32(cBlk[bi][yOff+(x&7)]) | uint32(mBlk[ci])<<8 | uint32(yBlk[ci])<<16 | uint32(kBlk[bi][yOff+(x&7)])<<24)
			binary.LittleEndian.PutUint32(dRow[x*4:], px)
		}
	}
}

// writeYCCKMCUToCMYK 将Adobe YCCK MCU经SIMD或查表精确转换为标准CMYK字节流
// 入参: dst 目标CMYK缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, h0/v0 亮度与黑版采样因子, yBlk/cbBlk/crBlk/kBlk 分量块
func writeYCCKMCUToCMYK(dst []byte, stride, w, h, mx, my, h0, v0 int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8, kBlk *[4][64]uint8) {
	if h0 == 2 && v0 == 2 && mx+16 <= w && my+16 <= h {
		simdJPEGMCU420YCCKToCMYK(dst[my*stride+mx*4:], stride, yBlk, cbBlk, crBlk, kBlk)
		return
	}
	maxY := min(v0*8, h-my)
	if simdHasAVX2 || simdHasNEON {
		if h0 == 1 && v0 == 1 && mx+8 <= w {
			for y := range maxY {
				off := y * 8
				dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+8)*4]
				simdYCbCr444RowToRGBA(dRow, yBlk[0][off:off+8], cbBlk[off:off+8], crBlk[off:off+8], 8)
				kr := kBlk[0][off : off+8]
				dRow[3], dRow[7], dRow[11], dRow[15] = ^kr[0], ^kr[1], ^kr[2], ^kr[3]
				dRow[19], dRow[23], dRow[27], dRow[31] = ^kr[4], ^kr[5], ^kr[6], ^kr[7]
			}
			return
		}
		if h0 == 2 && v0 == 1 && mx+16 <= w {
			var yRow [16]byte
			for y := range maxY {
				off := y * 8
				binary.LittleEndian.PutUint64(yRow[0:], binary.LittleEndian.Uint64(yBlk[0][off:]))
				binary.LittleEndian.PutUint64(yRow[8:], binary.LittleEndian.Uint64(yBlk[1][off:]))
				dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+16)*4]
				simdYCbCr42xRowToRGBA(dRow, yRow[:], cbBlk[off:off+8], crBlk[off:off+8], 8)
				kl := kBlk[0][off : off+8]
				kr := kBlk[1][off : off+8]
				dRow[3], dRow[7], dRow[11], dRow[15] = ^kl[0], ^kl[1], ^kl[2], ^kl[3]
				dRow[19], dRow[23], dRow[27], dRow[31] = ^kl[4], ^kl[5], ^kl[6], ^kl[7]
				dRow[35], dRow[39], dRow[43], dRow[47] = ^kr[0], ^kr[1], ^kr[2], ^kr[3]
				dRow[51], dRow[55], dRow[59], dRow[63] = ^kr[4], ^kr[5], ^kr[6], ^kr[7]
			}
			return
		}
		if h0 == 1 && v0 == 2 && mx+8 <= w {
			for y := range maxY {
				bi := y >> 3
				yOff := (y & 7) * 8
				cOff := (y >> 1) * 8
				dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+8)*4]
				simdYCbCr444RowToRGBA(dRow, yBlk[bi][yOff:yOff+8], cbBlk[cOff:cOff+8], crBlk[cOff:cOff+8], 8)
				kr := kBlk[bi][yOff : yOff+8]
				dRow[3], dRow[7], dRow[11], dRow[15] = ^kr[0], ^kr[1], ^kr[2], ^kr[3]
				dRow[19], dRow[23], dRow[27], dRow[31] = ^kr[4], ^kr[5], ^kr[6], ^kr[7]
			}
			return
		}
	}
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	if h0 == 1 && v0 == 1 && mx+8 <= w && my+8 <= h {
		for y := range 8 {
			off := y * 8
			yr, cbr, crr, kr := yBlk[0][off:off+8], cbBlk[off:off+8], crBlk[off:off+8], kBlk[0][off:off+8]
			dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+8)*4]
			for x := 0; x < 8; x += 2 {
				cb0, cr0 := cbr[x], crr[x]
				cb1, cr1 := cbr[x+1], crr[x+1]
				p0 := (ycbcrPixelPack(yr[x], crRTab[cr0], cbGTab[cb0]+crGTab[cr0], cbBTab[cb0]) & 0x00FFFFFF) | uint32(255-kr[x])<<24
				p1 := (ycbcrPixelPack(yr[x+1], crRTab[cr1], cbGTab[cb1]+crGTab[cr1], cbBTab[cb1]) & 0x00FFFFFF) | uint32(255-kr[x+1])<<24
				binary.LittleEndian.PutUint64(dRow[x*4:], uint64(p0)|uint64(p1)<<32)
			}
		}
		return
	}
	maxX := min(h0*8, w-mx)
	sxShift := uint(h0 - 1)
	syShift := uint(v0 - 1)
	for y := range maxY {
		biRow := (y >> 3) * h0
		yOff := (y & 7) * 8
		cRow := (y >> syShift) * 8
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			bi := biRow + (x >> 3)
			ci := cRow + (x >> sxShift)
			cb, cr := cbBlk[ci], crBlk[ci]
			px := (ycbcrPixelPack(yBlk[bi][yOff+(x&7)], crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]) & 0x00FFFFFF) | uint32(255-kBlk[bi][yOff+(x&7)])<<24
			binary.LittleEndian.PutUint32(dRow[x*4:], px)
		}
	}
}

// Release 幂等归还由池借用的CMYK像素底层缓冲，普通CMYKImage调用为空操作
func (c *CMYKImage) Release() {
	if c == nil || c.pooled == nil {
		return
	}
	h := c.pooled
	gen := c.poolGen
	c.pooled = nil
	c.poolGen = 0
	c.Data = nil
	c.Width = 0
	c.Height = 0
	c.Stride = 0
	globalSurfacePool.put(h, gen)
}

// AsCMYK 零拷贝返回标准库*image.CMYK视图
// 返回: *image.CMYK 共享像素视图
func (c *CMYKImage) AsCMYK() *image.CMYK {
	if c == nil || c.Width <= 0 || c.Height <= 0 || c.Stride < c.Width*4 || len(c.Data) < (c.Height-1)*c.Stride+c.Width*4 {
		return nil
	}
	return &image.CMYK{Pix: c.Data, Stride: c.Stride, Rect: image.Rect(0, 0, c.Width, c.Height)}
}

// refill 快速将比特流重填至56..63位，连续8字节无0xFF时走64-bit SWAR批量56-bit加载快路径
func (br *jpegBitReader) refill() {
	if br.marker == 0 && br.nBits < 56 && br.pos+8 <= br.end {
		w := binary.BigEndian.Uint64(br.data[br.pos:])
		if ((^w - 0x0101010101010101) & w & 0x8080808080808080) == 0 {
			addBytes := (63 - br.nBits) >> 3
			addBits := addBytes << 3
			br.bits |= (w >> (64 - addBits)) << (64 - br.nBits - addBits)
			br.nBits += addBits
			br.pos += int(addBytes)
			return
		}
	}
	if br.marker == 0 && br.nBits <= 32 && br.pos+4 <= br.end {
		w := binary.BigEndian.Uint32(br.data[br.pos:])
		if ((^w - 0x01010101) & w & 0x80808080) == 0 {
			br.bits |= uint64(w) << (32 - br.nBits)
			br.nBits += 32
			br.pos += 4
			return
		}
	}
	for br.nBits <= 56 {
		if br.marker != 0 || br.pos >= br.end {
			break
		}
		b := br.data[br.pos]
		br.pos++
		if b == 0xFF {
			for br.pos < br.end && br.data[br.pos] == 0xFF {
				br.pos++
			}
			if br.pos >= br.end {
				br.marker = jpegMarkerEOI
				break
			}
			next := br.data[br.pos]
			br.pos++
			if next != 0x00 {
				br.marker = next
				break
			}
		}
		br.bits |= uint64(b) << (56 - br.nBits)
		br.nBits += 8
	}
}

// decodeHuff 通过10位快速查表或11..16位规范表解码单个Huffman符号
// 入参: h 解码表指针
// 返回: byte 解码符号
func (br *jpegBitReader) decodeHuff(h *jpegDecHuff) byte {
	if br.nBits < 16 {
		br.refill()
	}
	if br.nBits == 0 {
		br.err = true
		return 0
	}
	if entry := h.lut[br.bits>>(64-jpegDecLutBits)]; entry != 0 {
		n := uint(entry >> 8)
		if n <= br.nBits {
			br.bits <<= n
			br.nBits -= n
			return byte(entry)
		}
		br.err = true
		return 0
	}
	if br.nBits < 16 {
		br.refill()
	}
	for length := jpegDecLutBits + 1; length <= 16; length++ {
		if uint(length) > br.nBits {
			br.err = true
			return 0
		}
		code := int32(br.bits >> uint(64-length))
		if code <= h.maxCode[length-1] {
			br.bits <<= uint(length)
			br.nBits -= uint(length)
			return h.vals[code+h.valOffset[length-1]]
		}
	}
	br.err = true
	return 0
}

// syncRestart 在DRI复位间隔边界校验并消费预期RST0..RST7标记后清空位缓冲
// 入参: expected 预期复位标记(0xD0..0xD7)
// 返回: bool 复位标记是否匹配
func (br *jpegBitReader) syncRestart(expected byte) bool {
	if br.marker == 0 {
		if br.nBits >= 8 {
			return false
		}
		for br.pos < br.end && br.data[br.pos] != 0xFF {
			br.pos++
		}
		for br.pos < br.end && br.data[br.pos] == 0xFF {
			br.pos++
		}
		if br.pos >= br.end {
			return false
		}
		br.marker = br.data[br.pos]
		br.pos++
	}
	if br.marker != expected {
		return false
	}
	br.bits = 0
	br.nBits = 0
	br.marker = 0
	return true
}
