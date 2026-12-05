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

// Package gfxgo 极高性能、全平台、零依赖的纯 Go 通用图形引擎
package gfxgo

import (
	"errors"
	"sync/atomic"
)

// 通用精度与默认细分容差常量
const (
	DefaultEpsilon   = 1e-9
	DefaultTolerance = 0.05
)

// FillRule 表示路径填充绕数规则
type FillRule uint8

// 路径填充规则枚举
const (
	FillNonZero FillRule = iota
	FillEvenOdd
)

// 公共错误定义
var (
	ErrInvalid     = errors.New("invalid argument")
	ErrLimit       = errors.New("resource limit exceeded")
	ErrUnsupported = errors.New("unsupported operation")
)

// nextResourceID 为不可变路径、表面与场景分配全局唯一单调标识，供后端缓存复用
var nextResourceID atomic.Uint64

// allocResourceID 分配非零稳定资源标识
// 返回: uint64 唯一资源标识
func allocResourceID() uint64 {
	return nextResourceID.Add(1)
}
