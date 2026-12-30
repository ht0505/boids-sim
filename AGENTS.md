# AGENTS.md - 3D Boids 水中シミュレーション開発ルール

## 1. プロジェクト概要
ブラウザ上で動作するフォトリアルな 3D Boids（イワシ群れ & カンパチ）水中シミュレーション Web アプリ。
設計・ビジュアル・パラメータの詳細は `DESIGN.md` および添付の完成イメージ画像（`image_ce3837.jpg`）に従う。
まずはローカル環境で動作確認し、その後静的サイト（`dist/`）としてサーバー（Firebase Hosting 等）へプライベート公開する前提で構築する。

## 2. 技術スタック・ディレクトリ構成
- **フレームワーク**: Vite + React 19 + TypeScript (Strict mode)
- **3D描画**: Three.js（WebGL2 / `InstancedMesh` 必須）
- **UI**: Tailwind CSS または軽量 CSS（グラスモーフィズム）
- **推奨ディレクトリ構成**:
  ```text
  src/
  ├── components/
  │   ├── UnderwaterCanvas.tsx  # Three.js描画・リサイズ・破棄管理
  │   ├── ControlPanel.tsx      # 右上の設定パネル（プリセット・スライダー）
  │   └── StatusBar.tsx         # 左下のステータス表示（FPS, 個体数）
  ├── core/
  │   ├── boidsEngine.ts        # Boids計算ロジック（Three.jsから独立）
  │   ├── fishGeometry.ts       # イワシ・カンパチのジオメトリ＆マテリアル生成
  │   └── environment.ts        # 海中フォグ・水面・ゴッドレイ生成
  ├── types/
  │   └── simulation.ts         # パラメータ・プリセットの型定義
  ├── constants/
  │   └── presets.ts            # Mobile / Standard / Ultra プリセット値
  └── App.tsx