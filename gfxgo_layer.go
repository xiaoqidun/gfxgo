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

import "context"

// MaskMode 定义柔边蒙版通道提取方式（支持Alpha与亮度通道）
type MaskMode uint8

// 软蒙版通道模式枚举
const (
	MaskAlpha MaskMode = iota
	MaskLuminosity
)

// SoftMask 描述任意矢量场景或像素表面构成的柔边透明蒙版
type SoftMask struct {
	Scene    *Scene
	Surface  *Surface
	Bounds   Rect
	Matrix   Matrix
	Mode     MaskMode
	Backdrop Color
	Transfer func(float32) float32
}

// Filter 定义可插拔图层像素后处理与背景滤镜Interface
type Filter interface {
	Apply(ctx context.Context, src *Surface) (*Surface, error)
}

// LayerSpec 配置统一合成图层的裁剪、不透明度、混合模式、隔离/挖空、软蒙版与滤镜挂点
type LayerSpec struct {
	Clip           Path
	ClipRule       FillRule
	Opacity        float32
	HasOpacity     bool
	Blend          BlendMode
	Isolated       bool
	Knockout       bool
	Mask           *SoftMask
	Filter         Filter
	BackdropFilter Filter
	Bounds         *Rect
}

// effectiveOpacity 返回归一化后的图层透明度（未显式设置时为1）
// 返回: float32 有效透明度[0,1]
func (l LayerSpec) effectiveOpacity() float32 {
	if !l.HasOpacity && l.Opacity == 0 {
		return 1
	}
	return clampUnit32(l.Opacity)
}

// needsOffscreen 判断图层是否必须分配离屏隔离表面进行合成
// 返回: bool 是否需要离屏合成
func (l LayerSpec) needsOffscreen() bool {
	return l.effectiveOpacity() < 1 || l.Blend != BlendNormal || l.Isolated || l.Knockout || l.Mask != nil || l.Filter != nil || l.BackdropFilter != nil
}
