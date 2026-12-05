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

import (
	"context"
	"sync/atomic"
)

// Limits 限制单次渲染或几何计算的资源上限，零值字段采用DefaultLimits默认值
type Limits struct {
	MaxPixels      int64
	MaxEdges       int64
	MaxLayers      int
	MaxMemoryBytes int64
}

// budget 并发安全地跟踪单次任务累计的内存与边数预算
type budget struct {
	ctx    context.Context
	limits Limits
	mem    atomic.Int64
	edges  atomic.Int64
}

// DefaultLimits 返回兼顾大图渲染与防资源耗尽的默认资源上限
// 返回: Limits 默认资源限制
func DefaultLimits() Limits {
	return Limits{
		MaxPixels:      1 << 28,
		MaxEdges:       1 << 23,
		MaxLayers:      128,
		MaxMemoryBytes: 1 << 30,
	}
}

// normalized 将零值字段填充为默认上限
// 返回: Limits 归一化后的上限
func (l Limits) normalized() Limits {
	def := DefaultLimits()
	if l.MaxPixels <= 0 {
		l.MaxPixels = def.MaxPixels
	}
	if l.MaxEdges <= 0 {
		l.MaxEdges = def.MaxEdges
	}
	if l.MaxLayers <= 0 {
		l.MaxLayers = def.MaxLayers
	}
	if l.MaxMemoryBytes <= 0 {
		l.MaxMemoryBytes = def.MaxMemoryBytes
	}
	return l
}

// newBudget 构造带Context取消传播与预算限额的执行跟踪器
// 入参: ctx 取消Context, limits 资源限额
// 返回: *budget 预算跟踪器
func newBudget(ctx context.Context, limits Limits) *budget {
	if ctx == nil {
		ctx = context.Background()
	}
	return &budget{ctx: ctx, limits: limits.normalized()}
}

// checkContext 检查任务是否已取消
// 返回: error 取消错误
func (b *budget) checkContext() error {
	if err := b.ctx.Err(); err != nil {
		return err
	}
	return nil
}

// addMemory 记账新增临时内存字节数，超限时返回ErrLimit
// 入参: bytes 字节数
// 返回: error 预算错误
func (b *budget) addMemory(bytes int64) error {
	if bytes <= 0 {
		return nil
	}
	if b.mem.Add(bytes) > b.limits.MaxMemoryBytes {
		return ErrLimit
	}
	return nil
}

// addEdges 记账新增光栅边数量，超限时返回ErrLimit
// 入参: count 边数
// 返回: error 预算错误
func (b *budget) addEdges(count int64) error {
	if count <= 0 {
		return nil
	}
	if b.edges.Add(count) > b.limits.MaxEdges {
		return ErrLimit
	}
	return nil
}
