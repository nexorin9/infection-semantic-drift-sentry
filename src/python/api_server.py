"""
Python API Server Module
提供标准的 JSON-RPC 风格接口供 Node.js Web API 调用
支持通过 stdin/stdout 进行进程间通信
"""

import sys
import json
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime

# 导入 api_wrapper
try:
    from api_wrapper import (
        SemanticDriftEngine,
        EngineConfig,
        APIResponse,
        get_engine,
        init_engine,
        process_clinic_data,
        serialize_result,
        deserialize_request
    )
except ImportError:
    from api_wrapper import (
        SemanticDriftEngine,
        EngineConfig,
        APIResponse,
        get_engine,
        init_engine,
        process_clinic_data,
        serialize_result,
        deserialize_request
    )


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("api_server")


class JSONRPCServer:
    """简单的 JSON-RPC over stdin/stdout 服务器"""

    def __init__(self):
        self.engine: Optional[SemanticDriftEngine] = None
        self._initialized = False

    def initialize(self, config: Optional[Dict] = None) -> Dict:
        """初始化引擎"""
        try:
            if config:
                engine_config = EngineConfig.from_dict(config)
                self.engine = SemanticDriftEngine(engine_config)
            else:
                self.engine = get_engine()

            self._initialized = True
            logger.info("Python 引擎初始化完成")
            return {"status": "initialized", "initialized": True}
        except Exception as e:
            logger.error(f"引擎初始化失败: {e}")
            return {"status": "error", "error": str(e)}

    def process(self, complaints: List[str], dates: Optional[List[str]] = None,
                departments: Optional[List[str]] = None) -> Dict:
        """处理主诉数据"""
        if not self.engine:
            self.initialize()

        if not self.engine:
            return {"error": "Engine not initialized"}

        try:
            result = self.engine.process_complaints(complaints, dates, departments)
            return result.to_dict()
        except Exception as e:
            logger.error(f"处理失败: {e}")
            return {"error": str(e)}

    def detect_drift(self, distribution: List[float], date_str: Optional[str] = None) -> Dict:
        """单独执行漂移检测"""
        if not self.engine:
            return {"error": "Engine not initialized"}

        try:
            return self.engine.detect_drift(distribution, date_str)
        except Exception as e:
            logger.error(f"漂移检测失败: {e}")
            return {"error": str(e)}

    def update_ewma(self, js_divergence: float, date_str: Optional[str] = None) -> Dict:
        """更新 EWMA"""
        if not self.engine:
            return {"error": "Engine not initialized"}

        try:
            return self.engine.update_ewma(js_divergence, date_str)
        except Exception as e:
            logger.error(f"EWMA 更新失败: {e}")
            return {"error": str(e)}

    def evaluate_alert(self, ewma_result: Dict, department: str = "全院",
                      drift_result: Optional[Dict] = None) -> Dict:
        """评估告警"""
        if not self.engine:
            return {"error": "Engine not initialized"}

        try:
            return self.engine.evaluate_alert(ewma_result, department, drift_result)
        except Exception as e:
            logger.error(f"告警评估失败: {e}")
            return {"error": str(e)}

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if not self.engine:
            return {"error": "Engine not initialized"}

        try:
            return self.engine.get_statistics()
        except Exception as e:
            logger.error(f"获取统计失败: {e}")
            return {"error": str(e)}

    def reset(self) -> Dict:
        """重置引擎"""
        if not self.engine:
            return {"error": "Engine not initialized"}

        try:
            result = self.engine.reset()
            return result.to_dict()
        except Exception as e:
            logger.error(f"重置失败: {e}")
            return {"error": str(e)}

    def handle_request(self, request: Dict) -> Dict:
        """处理 JSON-RPC 请求"""
        method = request.get("method")
        params = request.get("params", {})
        id_ = request.get("id")

        try:
            if method == "initialize":
                result = self.initialize(params.get("config"))
            elif method == "process":
                result = self.process(
                    params.get("complaints", []),
                    params.get("dates"),
                    params.get("departments")
                )
            elif method == "detect_drift":
                result = self.detect_drift(
                    params.get("distribution", []),
                    params.get("date")
                )
            elif method == "update_ewma":
                result = self.update_ewma(
                    params.get("js_divergence", 0.0),
                    params.get("date")
                )
            elif method == "evaluate_alert":
                result = self.evaluate_alert(
                    params.get("ewma_result", {}),
                    params.get("department", "全院"),
                    params.get("drift_result")
                )
            elif method == "get_statistics":
                result = self.get_statistics()
            elif method == "reset":
                result = self.reset()
            elif method == "ping":
                result = {"status": "pong", "timestamp": datetime.now().isoformat()}
            else:
                result = {"error": f"Unknown method: {method}"}

            return {
                "id": id_,
                "status": "ok",
                "result": result
            }
        except Exception as e:
            logger.error(f"请求处理失败: {e}")
            return {
                "id": id_,
                "status": "error",
                "error": str(e)
            }


def main():
    """主入口 - 读取 stdin/stdout 进行 JSON-RPC 通信"""
    server = JSONRPCServer()

    # 初始化引擎
    init_result = server.initialize()
    print(f"READY:{json.dumps(init_result)}", flush=True)

    # 读取命令
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
            response = server.handle_request(request)
            print(f"RESULT:{json.dumps(response, ensure_ascii=False)}", flush=True)
        except json.JSONDecodeError as e:
            error_response = {
                "id": None,
                "status": "error",
                "error": f"Invalid JSON: {str(e)}"
            }
            print(f"RESULT:{json.dumps(error_response, ensure_ascii=False)}", flush=True)
        except Exception as e:
            error_response = {
                "id": None,
                "status": "error",
                "error": str(e)
            }
            print(f"RESULT:{json.dumps(error_response, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()