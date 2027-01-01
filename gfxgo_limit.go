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
	"context"
	"sync/atomic"
)

// Limits 限制单次渲染的可选资源上限，零值或非正字段表示不限制
type Limits struct {
	MaxPixels      int64
	MaxEdges       int64
	MaxLayers      int
	MaxMemoryBytes int64
}

// budget 并发安全地跟踪单次任务在用内存水位与累计边数预算
type budget struct {
	ctx    context.Context
	limits Limits
	mem    atomic.Int64
	edges  atomic.Int64
}

// DefaultLimits 返回兼顾大图渲染与防不可信输入资源耗尽的推荐资源上限
// 返回: Limits 推荐资源上限
func DefaultLimits() Limits {
	return Limits{
		MaxPixels:      1 << 28,
		MaxEdges:       1 << 23,
		MaxLayers:      128,
		MaxMemoryBytes: 1 << 30,
	}
}

// newBudget 构造带Context取消传播与可选资源限额的执行跟踪器
// 入参: ctx 取消Context, limits 资源限额（零值字段不限制）
// 返回: *budget 预算跟踪器
func newBudget(ctx context.Context, limits Limits) *budget {
	if ctx == nil {
		ctx = context.Background()
	}
	return &budget{ctx: ctx, limits: limits}
}

// checkContext 检查任务是否已取消
// 返回: error 取消错误
func (b *budget) checkContext() error {
	return b.ctx.Err()
}

// addMemory 记账新增在用临时内存字节数，配置上限且超限时返回ErrLimit且不修改水位
// 入参: bytes 字节数
// 返回: error 预算错误
func (b *budget) addMemory(bytes int64) error {
	if bytes <= 0 || b.limits.MaxMemoryBytes <= 0 {
		return nil
	}
	return b.addMemorySlow(bytes)
}

// addMemorySlow 在配置内存上限时执行无溢出CAS记账并在超限时保持原水位
// 入参: bytes 正字节数
// 返回: error 预算错误
//
//go:noinline
func (b *budget) addMemorySlow(bytes int64) error {
	limit := b.limits.MaxMemoryBytes
	if bytes > limit {
		return ErrLimit
	}
	for {
		cur := b.mem.Load()
		if cur > limit-bytes {
			return ErrLimit
		}
		if b.mem.CompareAndSwap(cur, cur+bytes) {
			return nil
		}
	}
}

// releaseMemory 释放临时内存时扣减在用内存水位
// 入参: bytes 字节数
func (b *budget) releaseMemory(bytes int64) {
	if bytes <= 0 || b.limits.MaxMemoryBytes <= 0 {
		return
	}
	b.mem.Add(-bytes)
}

// addEdges 记账新增光栅边数量，配置上限且超限时返回ErrLimit且不修改计数
// 入参: count 边数
// 返回: error 预算错误
func (b *budget) addEdges(count int64) error {
	if count <= 0 || b.limits.MaxEdges <= 0 {
		return nil
	}
	return b.addEdgesSlow(count)
}

// addEdgesSlow 在配置边数上限时执行无溢出CAS记账并在超限时保持原计数
// 入参: count 正边数
// 返回: error 预算错误
//
//go:noinline
func (b *budget) addEdgesSlow(count int64) error {
	limit := b.limits.MaxEdges
	if count > limit {
		return ErrLimit
	}
	for {
		cur := b.edges.Load()
		if cur > limit-count {
			return ErrLimit
		}
		if b.edges.CompareAndSwap(cur, cur+count) {
			return nil
		}
	}
}
