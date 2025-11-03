"""
Error Reviewer - Manual approval system for failed nodes.

Provides dashboard and retry mechanism for human intervention.
"""
from typing import Dict, List, Any, Optional
from datetime import datetime
import sqlite3
from pathlib import Path
import json


class ErrorReviewer:
    """
    Tracks and manages errors requiring human review.
    
    Features:
    - Error logging to SQLite
    - Manual approval/rejection interface
    - Retry mechanism with modifications
    - Error analytics
    """
    
    def __init__(self, db_path: str = "data/monitoring/errors.db"):
        """Initialize error reviewer with SQLite backend."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._init_db()
    
    def _init_db(self):
        """Create error tracking tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS errors (
                error_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                node_name TEXT NOT NULL,
                error_type TEXT NOT NULL,
                error_message TEXT,
                state_snapshot TEXT,
                occurred_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT DEFAULT 'pending',
                reviewed_at TIMESTAMP,
                reviewer_notes TEXT,
                retry_count INTEGER DEFAULT 0
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_student_status 
            ON errors(student_id, status)
        """)
        
        conn.commit()
        conn.close()
        
        print("[STATS] Initialized error tracking database")
    
    def log_error(
        self,
        student_id: str,
        job_id: str,
        node_name: str,
        error_type: str,
        error_message: str,
        state_snapshot: Dict[str, Any]
    ) -> int:
        """
        Log an error for review.
        
        Args:
            student_id: Student identifier
            job_id: Job identifier
            node_name: Graph node where error occurred
            error_type: Error category (validation_failed, llm_error, etc.)
            error_message: Detailed error message
            state_snapshot: Current state when error occurred
        
        Returns:
            error_id: Unique error ID for tracking
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO errors (
                student_id, job_id, node_name, error_type, 
                error_message, state_snapshot
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            job_id,
            node_name,
            error_type,
            error_message,
            json.dumps(state_snapshot)
        ))
        
        error_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        print(f"[WARNING] Logged error {error_id}: {node_name} - {error_type}")
        return error_id
    
    def get_pending_errors(
        self,
        student_id: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get errors awaiting review."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        if student_id:
            cursor.execute("""
                SELECT * FROM errors 
                WHERE student_id = ? AND status = 'pending'
                ORDER BY occurred_at DESC
                LIMIT ?
            """, (student_id, limit))
        else:
            cursor.execute("""
                SELECT * FROM errors 
                WHERE status = 'pending'
                ORDER BY occurred_at DESC
                LIMIT ?
            """, (limit,))
        
        errors = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        return errors
    
    def approve_error(
        self,
        error_id: int,
        reviewer_notes: str = "",
        retry: bool = False
    ) -> bool:
        """
        Approve error for retry or dismissal.
        
        Args:
            error_id: Error to approve
            reviewer_notes: Human reviewer's notes
            retry: Whether to retry the job
        
        Returns:
            Success status
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        status = "approved_retry" if retry else "approved_dismiss"
        
        cursor.execute("""
            UPDATE errors 
            SET status = ?, reviewed_at = ?, reviewer_notes = ?
            WHERE error_id = ?
        """, (status, datetime.now(), reviewer_notes, error_id))
        
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        if success:
            print(f"[OK] Approved error {error_id} (retry={retry})")
        
        return success
    
    def reject_error(self, error_id: int, reviewer_notes: str = "") -> bool:
        """Reject error (will not retry)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE errors 
            SET status = 'rejected', reviewed_at = ?, reviewer_notes = ?
            WHERE error_id = ?
        """, (datetime.now(), reviewer_notes, error_id))
        
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        if success:
            print(f"[ERROR] Rejected error {error_id}")
        
        return success
    
    def increment_retry(self, error_id: int) -> int:
        """Increment retry count for an error."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE errors 
            SET retry_count = retry_count + 1
            WHERE error_id = ?
        """, (error_id,))
        
        cursor.execute("SELECT retry_count FROM errors WHERE error_id = ?", (error_id,))
        retry_count = cursor.fetchone()[0]
        
        conn.commit()
        conn.close()
        
        return retry_count
    
    def get_error_statistics(self, student_id: Optional[str] = None) -> Dict[str, Any]:
        """Get error analytics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if student_id:
            where_clause = "WHERE student_id = ?"
            params = (student_id,)
        else:
            where_clause = ""
            params = ()
        
        # Total errors
        cursor.execute(f"SELECT COUNT(*) FROM errors {where_clause}", params)
        total_errors = cursor.fetchone()[0]
        
        # By status
        cursor.execute(f"""
            SELECT status, COUNT(*) 
            FROM errors {where_clause}
            GROUP BY status
        """, params)
        by_status = dict(cursor.fetchall())
        
        # By node
        cursor.execute(f"""
            SELECT node_name, COUNT(*) 
            FROM errors {where_clause}
            GROUP BY node_name
            ORDER BY COUNT(*) DESC
            LIMIT 5
        """, params)
        by_node = dict(cursor.fetchall())
        
        conn.close()
        
        return {
            "total_errors": total_errors,
            "by_status": by_status,
            "top_failing_nodes": by_node,
            "pending_count": by_status.get("pending", 0)
        }
    
    def clear_old_errors(self, days_old: int = 30) -> int:
        """Clear resolved errors older than specified days."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            DELETE FROM errors 
            WHERE status IN ('approved_dismiss', 'rejected')
            AND occurred_at < datetime('now', ? || ' days')
        """, (f'-{days_old}',))
        
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        
        print(f"[DELETE] Cleared {deleted} old errors")
        return deleted
