# Server 103

```bash
git clone https://github.com/dayelianxisheng/cxr.git
cd cxr
cp server/env.example server/.env
# 编辑 server/.env
bash server/launch_103.sh cxr_architecture queues/architecture_sweep.sh
bash server/monitor_103.sh
```

训练输出位于 `CXR_OUTPUT_ROOT`，不写入 Git 工作树。
