"""
数据持久化模块
使用 SQLite 存储检测结果、告警历史和基线数据
支持数据查询和导出功能
"""

import sqlite3
import json
import logging
import os
from datetime import datetime, date
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("persistence")


# 数据库文件路径
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "drift_sentry.db")


def get_db_path() -> str:
    """获取数据库文件路径"""
    return os.path.abspath(DB_PATH)


def ensure_data_dir():
    """确保 data 目录存在"""
    data_dir = os.path.dirname(get_db_path())
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)


class DatabaseSchema:
    """数据库 Schema 管理"""

    SCHEMA_SQL = """
    -- 检测结果表
    CREATE TABLE IF NOT EXISTS detection_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        department TEXT NOT NULL,
        js_divergence REAL NOT NULL,
        is_drift INTEGER NOT NULL,
        drift_level TEXT NOT NULL,
        threshold REAL,
        baseline_samples INTEGER,
        vocabulary_size INTEGER,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(date, department)
    );

    -- 创建检测结果索引
    CREATE INDEX IF NOT EXISTS idx_detection_date ON detection_results(date);
    CREATE INDEX IF NOT EXISTS idx_detection_dept ON detection_results(department);
    CREATE INDEX IF NOT EXISTS idx_detection_drift ON detection_results(is_drift);

    -- EWMA 结果表
    CREATE TABLE IF NOT EXISTS ewma_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        department TEXT NOT NULL,
        value REAL NOT NULL,
        ewma REAL NOT NULL,
        ucl REAL NOT NULL,
        lcl REAL NOT NULL,
        is_anomaly INTEGER NOT NULL,
        alert_level TEXT NOT NULL,
        z_score REAL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(date, department)
    );

    -- 创建 EWMA 结果索引
    CREATE INDEX IF NOT EXISTS idx_ewma_date ON ewma_results(date);
    CREATE INDEX IF NOT EXISTS idx_ewma_dept ON ewma_results(department);

    -- 告警历史表
    CREATE TABLE IF NOT EXISTS alert_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        department TEXT NOT NULL,
        alert_level TEXT NOT NULL,
        js_divergence REAL NOT NULL,
        ewma_value REAL NOT NULL,
        z_score REAL,
        drift_level TEXT,
        consecutive_count INTEGER DEFAULT 0,
        is_whitelisted INTEGER DEFAULT 0,
        season TEXT,
        message TEXT,
        details TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );

    -- 创建告警历史索引
    CREATE INDEX IF NOT EXISTS idx_alert_date ON alert_history(date);
    CREATE INDEX IF NOT EXISTS idx_alert_dept ON alert_history(department);
    CREATE INDEX IF NOT EXISTS idx_alert_level ON alert_history(alert_level);

    -- 基线数据表
    CREATE TABLE IF NOT EXISTS baselines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        department TEXT NOT NULL,
        baseline_vector TEXT NOT NULL,
        window_size INTEGER NOT NULL,
        vocabulary TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(date, department)
    );

    -- 创建基线数据索引
    CREATE INDEX IF NOT EXISTS idx_baseline_date ON baselines(date);
    CREATE INDEX IF NOT EXISTS idx_baseline_dept ON baselines(department);

    -- 系统配置表
    CREATE TABLE IF NOT EXISTS system_config (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    );

    -- 漂移事件表（用于标注和分析）
    CREATE TABLE IF NOT EXISTS drift_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        start_date TEXT NOT NULL,
        end_date TEXT,
        department TEXT NOT NULL,
        drift_level TEXT NOT NULL,
        confirmed INTEGER DEFAULT 0,
        notes TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );

    -- 创建漂移事件索引
    CREATE INDEX IF NOT EXISTS idx_drift_event_date ON drift_events(start_date);
    CREATE INDEX IF NOT EXISTS idx_drift_event_dept ON drift_events(department);
    """

    @classmethod
    def create_tables(cls, conn: sqlite3.Connection) -> None:
        """创建所有表"""
        cursor = conn.cursor()
        cursor.executescript(cls.SCHEMA_SQL)
        conn.commit()
        logger.info("数据库表创建完成")


class PersistenceManager:
    """持久化管理器"""

    def __init__(self, db_path: Optional[str] = None):
        """
        初始化持久化管理器

        Args:
            db_path: 数据库文件路径（可选）
        """
        self.db_path = db_path or get_db_path()
        ensure_data_dir()
        self._ensure_database()

    def _ensure_database(self) -> None:
        """确保数据库和表结构存在"""
        conn = self.get_connection()
        try:
            DatabaseSchema.create_tables(conn)
        finally:
            conn.close()

    def get_connection(self) -> sqlite3.Connection:
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # ==================== 检测结果存储 ====================

    def save_detection_result(self, result: Dict) -> int:
        """
        保存检测结果

        Args:
            result: 检测结果字典，包含 date, department, js_divergence, is_drift,
                   drift_level, threshold, baseline_samples, vocabulary_size

        Returns:
            插入的记录 ID
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO detection_results
                (date, department, js_divergence, is_drift, drift_level, threshold, baseline_samples, vocabulary_size)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                result.get("date"),
                result.get("department"),
                result.get("js_divergence", 0.0),
                1 if result.get("is_drift") else 0,
                result.get("drift_level", "none"),
                result.get("threshold"),
                result.get("baseline_samples"),
                result.get("vocabulary_size")
            ))
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def save_detection_results_batch(self, results: List[Dict]) -> int:
        """
        批量保存检测结果

        Args:
            results: 检测结果列表

        Returns:
            插入的记录数
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            data = [
                (
                    r.get("date"),
                    r.get("department"),
                    r.get("js_divergence", 0.0),
                    1 if r.get("is_drift") else 0,
                    r.get("drift_level", "none"),
                    r.get("threshold"),
                    r.get("baseline_samples"),
                    r.get("vocabulary_size")
                )
                for r in results
            ]
            cursor.executemany("""
                INSERT OR REPLACE INTO detection_results
                (date, department, js_divergence, is_drift, drift_level, threshold, baseline_samples, vocabulary_size)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, data)
            conn.commit()
            return cursor.rowcount
        finally:
            conn.close()

    def get_detection_results(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        department: Optional[str] = None,
        is_drift: Optional[bool] = None,
        limit: int = 1000
    ) -> List[Dict]:
        """
        查询检测结果

        Args:
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
            department: 科室名称
            is_drift: 是否漂移
            limit: 返回数量限制

        Returns:
            检测结果列表
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            query = "SELECT * FROM detection_results WHERE 1=1"
            params = []

            if start_date:
                query += " AND date >= ?"
                params.append(start_date)
            if end_date:
                query += " AND date <= ?"
                params.append(end_date)
            if department:
                query += " AND department = ?"
                params.append(department)
            if is_drift is not None:
                query += " AND is_drift = ?"
                params.append(1 if is_drift else 0)

            query += " ORDER BY date DESC LIMIT ?"
            params.append(limit)

            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    # ==================== EWMA 结果存储 ====================

    def save_ewma_result(self, result: Dict) -> int:
        """
        保存 EWMA 结果

        Args:
            result: EWMA 结果字典

        Returns:
            插入的记录 ID
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO ewma_results
                (date, department, value, ewma, ucl, lcl, is_anomaly, alert_level, z_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                result.get("date"),
                result.get("department"),
                result.get("value", 0.0),
                result.get("ewma_value", result.get("ewma", 0.0)),
                result.get("ucl", 0.0),
                result.get("lcl", 0.0),
                1 if result.get("is_anomaly") else 0,
                result.get("alert_level", "normal"),
                result.get("z_score", 0.0)
            ))
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_ewma_results(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        department: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict]:
        """
        查询 EWMA 结果

        Args:
            start_date: 开始日期
            end_date: 结束日期
            department: 科室名称
            limit: 返回数量限制

        Returns:
            EWMA 结果列表
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            query = "SELECT * FROM ewma_results WHERE 1=1"
            params = []

            if start_date:
                query += " AND date >= ?"
                params.append(start_date)
            if end_date:
                query += " AND date <= ?"
                params.append(end_date)
            if department:
                query += " AND department = ?"
                params.append(department)

            query += " ORDER BY date DESC LIMIT ?"
            params.append(limit)

            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    # ==================== 告警历史存储 ====================

    def save_alert(self, alert: Dict) -> int:
        """
        保存告警记录

        Args:
            alert: 告警字典

        Returns:
            插入的记录 ID
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            details = alert.get("details", {})
            if isinstance(details, dict):
                details = json.dumps(details, ensure_ascii=False)

            cursor.execute("""
                INSERT INTO alert_history
                (date, department, alert_level, js_divergence, ewma_value, z_score,
                 drift_level, consecutive_count, is_whitelisted, season, message, details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                alert.get("date"),
                alert.get("department"),
                alert.get("alert_level"),
                alert.get("js_divergence", 0.0),
                alert.get("ewma_value", 0.0),
                alert.get("z_score", 0.0),
                alert.get("drift_level"),
                alert.get("consecutive_count", 0),
                1 if alert.get("is_whitelisted") else 0,
                alert.get("season"),
                alert.get("message"),
                details
            ))
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def save_alerts_batch(self, alerts: List[Dict]) -> int:
        """
        批量保存告警记录

        Args:
            alerts: 告警列表

        Returns:
            插入的记录数
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            data = []
            for alert in alerts:
                details = alert.get("details", {})
                if isinstance(details, dict):
                    details = json.dumps(details, ensure_ascii=False)
                data.append((
                    alert.get("date"),
                    alert.get("department"),
                    alert.get("alert_level"),
                    alert.get("js_divergence", 0.0),
                    alert.get("ewma_value", 0.0),
                    alert.get("z_score", 0.0),
                    alert.get("drift_level"),
                    alert.get("consecutive_count", 0),
                    1 if alert.get("is_whitelisted") else 0,
                    alert.get("season"),
                    alert.get("message"),
                    details
                ))

            cursor.executemany("""
                INSERT INTO alert_history
                (date, department, alert_level, js_divergence, ewma_value, z_score,
                 drift_level, consecutive_count, is_whitelisted, season, message, details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, data)
            conn.commit()
            return cursor.rowcount
        finally:
            conn.close()

    def get_alerts(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        department: Optional[str] = None,
        alert_level: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict]:
        """
        查询告警历史

        Args:
            start_date: 开始日期
            end_date: 结束日期
            department: 科室名称
            alert_level: 告警等级
            limit: 返回数量限制

        Returns:
            告警列表
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            query = "SELECT * FROM alert_history WHERE 1=1"
            params = []

            if start_date:
                query += " AND date >= ?"
                params.append(start_date)
            if end_date:
                query += " AND date <= ?"
                params.append(end_date)
            if department:
                query += " AND department = ?"
                params.append(department)
            if alert_level:
                query += " AND alert_level = ?"
                params.append(alert_level)

            query += " ORDER BY date DESC LIMIT ?"
            params.append(limit)

            cursor.execute(query, params)
            rows = cursor.fetchall()
            results = []
            for row in rows:
                r = dict(row)
                # 解析 details JSON
                if r.get("details"):
                    try:
                        r["details"] = json.loads(r["details"])
                    except:
                        pass
                results.append(r)
            return results
        finally:
            conn.close()

    def get_alert_statistics(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> Dict:
        """
        获取告警统计信息

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            统计信息字典
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            base_query = "WHERE 1=1"
            params = []

            if start_date:
                base_query += " AND date >= ?"
                params.append(start_date)
            if end_date:
                base_query += " AND date <= ?"
                params.append(end_date)

            # 总告警数
            cursor.execute(f"SELECT COUNT(*) as total FROM alert_history {base_query}", params)
            total = cursor.fetchone()["total"]

            # 按等级统计
            cursor.execute(f"""
                SELECT alert_level, COUNT(*) as count
                FROM alert_history {base_query}
                GROUP BY alert_level
            """, params)
            by_level = {row["alert_level"]: row["count"] for row in cursor.fetchall()}

            # 按科室统计
            cursor.execute(f"""
                SELECT department, COUNT(*) as count
                FROM alert_history {base_query}
                GROUP BY department
                ORDER BY count DESC
                LIMIT 10
            """, params)
            by_department = {row["department"]: row["count"] for row in cursor.fetchall()}

            # 最近告警
            cursor.execute(f"""
                SELECT date, department, alert_level, message
                FROM alert_history {base_query}
                ORDER BY date DESC
                LIMIT 5
            """, params)
            recent = [dict(row) for row in cursor.fetchall()]

            return {
                "total_alerts": total,
                "by_level": by_level,
                "by_department": by_department,
                "recent_alerts": recent
            }
        finally:
            conn.close()

    # ==================== 基线数据存储 ====================

    def save_baseline(
        self,
        date_str: str,
        department: str,
        baseline_vector: np.ndarray,
        window_size: int,
        vocabulary: List[str]
    ) -> int:
        """
        保存基线数据

        Args:
            date_str: 日期字符串
            department: 科室名称
            baseline_vector: 基线向量
            window_size: 窗口大小
            vocabulary: 词汇表

        Returns:
            插入的记录 ID
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()

            # 将 numpy 数组转换为 JSON
            if isinstance(baseline_vector, np.ndarray):
                vector_json = json.dumps(baseline_vector.tolist())
            else:
                vector_json = json.dumps(list(baseline_vector))

            vocab_json = json.dumps(vocabulary, ensure_ascii=False)

            cursor.execute("""
                INSERT OR REPLACE INTO baselines
                (date, department, baseline_vector, window_size, vocabulary)
                VALUES (?, ?, ?, ?, ?)
            """, (date_str, department, vector_json, window_size, vocab_json))
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_baseline(
        self,
        date_str: Optional[str] = None,
        department: Optional[str] = None
    ) -> Optional[Dict]:
        """
        获取基线数据

        Args:
            date_str: 日期字符串（可选，获取最近的）
            department: 科室名称（可选）

        Returns:
            基线数据字典或 None
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            query = "SELECT * FROM baselines WHERE 1=1"
            params = []

            if department:
                query += " AND department = ?"
                params.append(department)

            if date_str:
                query += " AND date <= ?"
                params.append(date_str)
                query += " ORDER BY date DESC LIMIT 1"
            else:
                query += " ORDER BY date DESC LIMIT 1"

            cursor.execute(query, params)
            row = cursor.fetchone()

            if row:
                r = dict(row)
                # 解析 JSON
                try:
                    r["baseline_vector"] = json.loads(r["baseline_vector"])
                    r["vocabulary"] = json.loads(r["vocabulary"])
                except:
                    pass
                return r
            return None
        finally:
            conn.close()

    def get_all_baselines(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        department: Optional[str] = None
    ) -> List[Dict]:
        """
        获取所有基线数据

        Args:
            start_date: 开始日期
            end_date: 结束日期
            department: 科室名称

        Returns:
            基线数据列表
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            query = "SELECT * FROM baselines WHERE 1=1"
            params = []

            if start_date:
                query += " AND date >= ?"
                params.append(start_date)
            if end_date:
                query += " AND date <= ?"
                params.append(end_date)
            if department:
                query += " AND department = ?"
                params.append(department)

            query += " ORDER BY date DESC"

            cursor.execute(query, params)
            rows = cursor.fetchall()
            results = []
            for row in rows:
                r = dict(row)
                try:
                    r["baseline_vector"] = json.loads(r["baseline_vector"])
                    r["vocabulary"] = json.loads(r["vocabulary"])
                except:
                    pass
                results.append(r)
            return results
        finally:
            conn.close()

    # ==================== 系统配置 ====================

    def save_config(self, key: str, value: Any) -> None:
        """
        保存系统配置

        Args:
            key: 配置键
            value: 配置值
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            else:
                value = str(value)
            cursor.execute("""
                INSERT OR REPLACE INTO system_config (key, value, updated_at)
                VALUES (?, ?, ?)
            """, (key, value, datetime.now().isoformat()))
            conn.commit()
        finally:
            conn.close()

    def get_config(self, key: str, default: Any = None) -> Any:
        """
        获取系统配置

        Args:
            key: 配置键
            default: 默认值

        Returns:
            配置值或默认值
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM system_config WHERE key = ?", (key,))
            row = cursor.fetchone()
            if row:
                value = row["value"]
                # 尝试解析 JSON
                try:
                    return json.loads(value)
                except:
                    return value
            return default
        finally:
            conn.close()

    # ==================== 漂移事件 ====================

    def save_drift_event(
        self,
        start_date: str,
        department: str,
        drift_level: str,
        end_date: Optional[str] = None,
        confirmed: bool = False,
        notes: Optional[str] = None
    ) -> int:
        """
        保存漂移事件

        Args:
            start_date: 开始日期
            department: 科室
            drift_level: 漂移等级
            end_date: 结束日期
            confirmed: 是否已确认
            notes: 备注

        Returns:
            事件 ID
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO drift_events
                (start_date, end_date, department, drift_level, confirmed, notes)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (start_date, end_date, department, drift_level, 1 if confirmed else 0, notes))
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_drift_events(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        department: Optional[str] = None,
        confirmed: Optional[bool] = None
    ) -> List[Dict]:
        """
        查询漂移事件

        Args:
            start_date: 开始日期
            end_date: 结束日期
            department: 科室
            confirmed: 是否已确认

        Returns:
            漂移事件列表
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            query = "SELECT * FROM drift_events WHERE 1=1"
            params = []

            if start_date:
                query += " AND start_date >= ?"
                params.append(start_date)
            if end_date:
                query += " AND start_date <= ?"
                params.append(end_date)
            if department:
                query += " AND department = ?"
                params.append(department)
            if confirmed is not None:
                query += " AND confirmed = ?"
                params.append(1 if confirmed else 0)

            query += " ORDER BY start_date DESC"

            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    # ==================== 数据导出 ====================

    def export_to_dict(self) -> Dict:
        """
        导出所有数据为字典（用于备份）

        Returns:
            包含所有表数据的字典
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            data = {}

            # 导出检测结果
            cursor.execute("SELECT * FROM detection_results ORDER BY date DESC")
            data["detection_results"] = [dict(row) for row in cursor.fetchall()]

            # 导出 EWMA 结果
            cursor.execute("SELECT * FROM ewma_results ORDER BY date DESC")
            data["ewma_results"] = [dict(row) for row in cursor.fetchall()]

            # 导出告警历史
            cursor.execute("SELECT * FROM alert_history ORDER BY date DESC")
            data["alert_history"] = [dict(row) for row in cursor.fetchall()]

            # 导出基线数据
            cursor.execute("SELECT * FROM baselines ORDER BY date DESC")
            data["baselines"] = [dict(row) for row in cursor.fetchall()]

            # 导出漂移事件
            cursor.execute("SELECT * FROM drift_events ORDER BY start_date DESC")
            data["drift_events"] = [dict(row) for row in cursor.fetchall()]

            # 导出系统配置
            cursor.execute("SELECT * FROM system_config")
            data["system_config"] = {row["key"]: row["value"] for row in cursor.fetchall()}

            return data
        finally:
            conn.close()

    def import_from_dict(self, data: Dict) -> int:
        """
        从字典导入数据（用于恢复）

        Args:
            data: 包含数据的字典

        Returns:
            导入的记录数
        """
        conn = self.get_connection()
        count = 0
        try:
            cursor = conn.cursor()

            # 导入检测结果
            if "detection_results" in data:
                for row in data["detection_results"]:
                    cursor.execute("""
                        INSERT OR REPLACE INTO detection_results
                        (date, department, js_divergence, is_drift, drift_level, threshold, baseline_samples, vocabulary_size)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        row["date"], row["department"], row["js_divergence"],
                        row["is_drift"], row["drift_level"], row.get("threshold"),
                        row.get("baseline_samples"), row.get("vocabulary_size")
                    ))
                    count += 1

            # 导入 EWMA 结果
            if "ewma_results" in data:
                for row in data["ewma_results"]:
                    cursor.execute("""
                        INSERT OR REPLACE INTO ewma_results
                        (date, department, value, ewma, ucl, lcl, is_anomaly, alert_level, z_score)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        row["date"], row["department"], row["value"],
                        row["ewma"], row["ucl"], row["lcl"],
                        row["is_anomaly"], row["alert_level"], row.get("z_score", 0.0)
                    ))
                    count += 1

            # 导入告警历史
            if "alert_history" in data:
                for row in data["alert_history"]:
                    details = row.get("details", "{}")
                    if isinstance(details, dict):
                        details = json.dumps(details, ensure_ascii=False)
                    cursor.execute("""
                        INSERT INTO alert_history
                        (date, department, alert_level, js_divergence, ewma_value, z_score,
                         drift_level, consecutive_count, is_whitelisted, season, message, details)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        row["date"], row["department"], row["alert_level"],
                        row["js_divergence"], row["ewma_value"], row.get("z_score", 0.0),
                        row.get("drift_level"), row.get("consecutive_count", 0),
                        row.get("is_whitelisted", 0), row.get("season"),
                        row.get("message"), details
                    ))
                    count += 1

            conn.commit()
            return count
        finally:
            conn.close()

    def clear_old_data(self, days: int = 90) -> int:
        """
        清理旧数据

        Args:
            days: 保留最近多少天的数据

        Returns:
            删除的记录数
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            from datetime import timedelta
            cutoff_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

            count = 0

            # 清理检测结果
            cursor.execute("DELETE FROM detection_results WHERE date < ?", (cutoff_date,))
            count += cursor.rowcount

            # 清理 EWMA 结果
            cursor.execute("DELETE FROM ewma_results WHERE date < ?", (cutoff_date,))
            count += cursor.rowcount

            # 清理告警历史
            cursor.execute("DELETE FROM alert_history WHERE date < ?", (cutoff_date,))
            count += cursor.rowcount

            # 清理基线数据（保留最近的）
            cursor.execute("""
                DELETE FROM baselines WHERE id NOT IN (
                    SELECT id FROM baselines ORDER BY date DESC LIMIT 100
                ) AND date < ?
            """, (cutoff_date,))
            count += cursor.rowcount

            conn.commit()
            logger.info(f"清理了 {count} 条旧数据")
            return count
        finally:
            conn.close()

    def get_database_info(self) -> Dict:
        """获取数据库信息"""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            info = {"db_path": self.db_path}

            tables = [
                "detection_results", "ewma_results", "alert_history",
                "baselines", "drift_events", "system_config"
            ]

            for table in tables:
                try:
                    cursor.execute(f"SELECT COUNT(*) as count FROM {table}")
                    info[f"{table}_count"] = cursor.fetchone()["count"]
                except:
                    info[f"{table}_count"] = 0

            return info
        finally:
            conn.close()


# 全局持久化管理器实例
_persistence_manager: Optional[PersistenceManager] = None


def get_persistence_manager(db_path: Optional[str] = None) -> PersistenceManager:
    """获取全局持久化管理器实例"""
    global _persistence_manager
    if _persistence_manager is None:
        _persistence_manager = PersistenceManager(db_path)
    return _persistence_manager


def save_detection_to_db(result: Dict) -> int:
    """便捷函数：保存检测结果到数据库"""
    return get_persistence_manager().save_detection_result(result)


def save_alert_to_db(alert: Dict) -> int:
    """便捷函数：保存告警到数据库"""
    return get_persistence_manager().save_alert(alert)


def get_alerts_from_db(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    department: Optional[str] = None,
    alert_level: Optional[str] = None,
    limit: int = 1000
) -> List[Dict]:
    """便捷函数：从数据库获取告警"""
    return get_persistence_manager().get_alerts(
        start_date, end_date, department, alert_level, limit
    )


def get_db_info() -> Dict:
    """便捷函数：获取数据库信息"""
    return get_persistence_manager().get_database_info()


if __name__ == "__main__":
    # 测试代码
    print("=== 数据持久化模块测试 ===\n")

    # 初始化数据库
    pm = PersistenceManager()
    print(f"数据库路径: {pm.db_path}")

    # 测试保存检测结果
    print("\n【测试】保存检测结果:")
    result_id = pm.save_detection_result({
        "date": "2026-04-09",
        "department": "内科",
        "js_divergence": 0.25,
        "is_drift": True,
        "drift_level": "high",
        "threshold": 0.2,
        "baseline_samples": 30,
        "vocabulary_size": 500
    })
    print(f"  保存成功，ID: {result_id}")

    # 测试保存告警
    print("\n【测试】保存告警:")
    alert_id = pm.save_alert({
        "date": "2026-04-09",
        "department": "内科",
        "alert_level": "warning",
        "js_divergence": 0.25,
        "ewma_value": 0.22,
        "z_score": 2.5,
        "drift_level": "high",
        "consecutive_count": 2,
        "is_whitelisted": False,
        "season": "non_flu_season",
        "message": "【内科】非流感季警告：JS-divergence=0.2500，EWMA=0.2200，超出预期波动"
    })
    print(f"  保存成功，ID: {alert_id}")

    # 测试保存基线
    print("\n【测试】保存基线:")
    import numpy as np
    baseline_vec = np.random.rand(10)
    baseline_id = pm.save_baseline(
        date_str="2026-04-09",
        department="内科",
        baseline_vector=baseline_vec,
        window_size=30,
        vocabulary=["发热", "咳嗽", "腹泻", "呕吐", "皮疹", "头痛", "咽痛", "乏力", "胸痛", "腹痛"]
    )
    print(f"  保存成功，ID: {baseline_id}")

    # 测试查询
    print("\n【测试】查询告警:")
    alerts = pm.get_alerts(limit=5)
    print(f"  查询到 {len(alerts)} 条告警")
    for a in alerts[:2]:
        print(f"    {a['date']} {a['department']}: {a['alert_level']}")

    # 测试统计
    print("\n【测试】告警统计:")
    stats = pm.get_alert_statistics()
    print(f"  总告警数: {stats['total_alerts']}")
    print(f"  按等级: {stats['by_level']}")

    # 测试基线获取
    print("\n【测试】获取基线:")
    baseline = pm.get_baseline(department="内科")
    if baseline:
        print(f"  找到基线，词汇表大小: {len(baseline.get('vocabulary', []))}")

    # 测试数据库信息
    print("\n【测试】数据库信息:")
    info = pm.get_database_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    print("\n=== 数据持久化模块测试完成 ===")