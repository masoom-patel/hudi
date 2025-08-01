from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash, send_file
import os
import sys
import pandas as pd
import psutil
from pyspark.sql import SparkSession
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.utils
import time
import json
from datetime import datetime, timedelta
import numpy as np
import io
from werkzeug.utils import secure_filename

# ----- Flask App Configuration -----
app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# ----- Constants and Configuration -----
APP_TITLE = "Hudi Analytics Dashboard"
DEFAULT_HUDI_PATH = "file:///C:/tmp/hudi_csv_data/okt"
DEFAULT_TABLE_NAME = "okt_table"
MAX_ROWS_DISPLAY = 100
MAX_QUERY_HISTORY = 10

# Global variables to store application state
spark_session = None
table_loaded = False
last_df = None
table_name = None
schema_info = None
query_history = []
saved_views = {}
dashboard_config = {
    "charts": [
        {"type": "kpi", "title": "Total Records", "metric": "count", "column": None},
        {"type": "kpi", "title": "Unique Patients", "metric": "unique", "column": "PatientID"},
        {"type": "bar", "title": "Top Diagnoses", "x_col": "Diagnosis", "y_col": "count", "limit": 5},
        {"type": "pie", "title": "Gender Distribution", "values_col": "count", "names_col": "Gender"}
    ]
}

# ----- Utility Functions -----
def create_spark_session():
    """Create and configure a Spark session suitable for Hudi operations."""
    try:
        spark = SparkSession.builder \
            .appName("Hudi Analytics Dashboard") \
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
            .config("spark.sql.hive.convertMetastoreParquet", "false") \
            .config("spark.sql.hive.convertMetastoreOrc", "false") \
            .config("spark.sql.extensions", "org.apache.spark.sql.hudi.HoodieSparkSessionExtension") \
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.hudi.catalog.HoodieCatalog") \
            .getOrCreate()
        return spark
    except Exception as e:
        print(f"Failed to create Spark session: {str(e)}")
        return None

def load_hudi_table(spark, hudi_path, table_name_param):
    """Load a Hudi table and create a view."""
    global schema_info, last_df, table_name
    try:
        spark.read.format("hudi").load(hudi_path).createOrReplaceTempView(table_name_param)
        
        # Load schema info
        df_info = spark.sql(f"DESCRIBE {table_name_param}")
        schema_info = df_info.toPandas()
        
        # Load initial data sample
        initial_df = spark.sql(f"SELECT * FROM {table_name_param} LIMIT 1000")
        last_df = initial_df.toPandas()
        table_name = table_name_param
        
        return True
    except Exception as e:
        print(f"Failed to load Hudi table: {str(e)}")
        return False

def execute_query(query):
    """Execute a SQL query and return results with timing information."""
    global last_df, query_history
    try:
        start_time = time.time()
        result_df = spark_session.sql(query).toPandas()
        execution_time = time.time() - start_time
        
        # Update the last dataframe
        last_df = result_df
        
        # Add to query history (limit size)
        if query not in query_history:
            query_history.append(query)
            if len(query_history) > MAX_QUERY_HISTORY:
                query_history.pop(0)
        
        return result_df, execution_time, None
    except Exception as e:
        return None, 0, str(e)

def calculate_kpi_value(chart_config, df):
    """Calculate KPI value based on chart configuration."""
    if chart_config["metric"] == "count":
        return len(df)
    elif chart_config["metric"] == "sum" and chart_config["column"]:
        return df[chart_config["column"]].sum()
    elif chart_config["metric"] == "avg" and chart_config["column"]:
        return df[chart_config["column"]].mean()
    elif chart_config["metric"] == "min" and chart_config["column"]:
        return df[chart_config["column"]].min()
    elif chart_config["metric"] == "max" and chart_config["column"]:
        return df[chart_config["column"]].max()
    elif chart_config["metric"] == "unique" and chart_config["column"]:
        return df[chart_config["column"]].nunique()
    else:
        return "N/A"

def format_kpi_value(value):
    """Format KPI value appropriately."""
    if isinstance(value, (int, float)):
        if value > 1000:
            return f"{value:,.0f}"
        elif value > 100:
            return f"{value:.1f}"
        else:
            return f"{value:.2f}"
    else:
        return str(value)

def create_chart_json(chart_config, df):
    """Create Plotly chart JSON for a given chart configuration."""
    try:
        if chart_config["type"] == "bar":
            if chart_config["y_col"] == "count":
                data = df[chart_config["x_col"]].value_counts().reset_index()
                data.columns = [chart_config["x_col"], "count"]
                data = data.sort_values("count", ascending=False).head(chart_config.get("limit", 10))
                fig = px.bar(data, x=chart_config["x_col"], y="count", 
                           title=chart_config["title"], color_discrete_sequence=['#0078D4'])
            else:
                data = df.groupby(chart_config["x_col"])[chart_config["y_col"]].mean().reset_index()
                data = data.sort_values(chart_config["y_col"], ascending=False).head(chart_config.get("limit", 10))
                fig = px.bar(data, x=chart_config["x_col"], y=chart_config["y_col"], 
                           title=chart_config["title"], color_discrete_sequence=['#0078D4'])
            
        elif chart_config["type"] == "pie":
            if chart_config["values_col"] == "count":
                data = df[chart_config["names_col"]].value_counts().reset_index()
                data.columns = [chart_config["names_col"], "count"]
                fig = px.pie(data, names=chart_config["names_col"], values="count", 
                           title=chart_config["title"])
            else:
                data = df.groupby(chart_config["names_col"])[chart_config["values_col"]].sum().reset_index()
                fig = px.pie(data, names=chart_config["names_col"], values=chart_config["values_col"], 
                           title=chart_config["title"])
        
        elif chart_config["type"] == "line":
            if chart_config["y_col"] == "count":
                data = df[chart_config["x_col"]].value_counts().reset_index()
                data.columns = [chart_config["x_col"], "count"]
                data = data.sort_values(chart_config["x_col"]).head(chart_config.get("limit", 10))
                fig = px.line(data, x=chart_config["x_col"], y="count", markers=True,
                            title=chart_config["title"], color_discrete_sequence=['#0078D4'])
            else:
                data = df.groupby(chart_config["x_col"])[chart_config["y_col"]].mean().reset_index()
                data = data.sort_values(chart_config["x_col"]).head(chart_config.get("limit", 10))
                fig = px.line(data, x=chart_config["x_col"], y=chart_config["y_col"], markers=True,
                            title=chart_config["title"], color_discrete_sequence=['#0078D4'])
        
        elif chart_config["type"] == "scatter":
            if chart_config.get("color_col"):
                fig = px.scatter(df, x=chart_config["x_col"], y=chart_config["y_col"], 
                               color=chart_config["color_col"], title=chart_config["title"])
            else:
                fig = px.scatter(df, x=chart_config["x_col"], y=chart_config["y_col"], 
                               title=chart_config["title"], color_discrete_sequence=['#0078D4'])
        
        else:
            return None
        
        fig.update_layout(margin=dict(t=40, b=0, l=0, r=0))
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    
    except Exception as e:
        print(f"Error creating chart: {str(e)}")
        return None

# ----- Flask Routes -----
@app.route('/')
def home():
    """Home page with dashboard overview."""
    global table_loaded, last_df, dashboard_config
    
    context = {
        'app_title': APP_TITLE,
        'table_loaded': table_loaded,
        'current_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'table_name': table_name
    }
    
    if table_loaded and last_df is not None:
        # Calculate KPI metrics
        kpis = []
        viz_charts = []
        
        for chart in dashboard_config["charts"]:
            if chart["type"] == "kpi":
                value = calculate_kpi_value(chart, last_df)
                formatted_value = format_kpi_value(value)
                kpis.append({
                    'title': chart["title"],
                    'value': formatted_value
                })
            else:
                chart_json = create_chart_json(chart, last_df)
                if chart_json:
                    viz_charts.append({
                        'title': chart["title"],
                        'chart_json': chart_json,
                        'chart_id': f"chart_{len(viz_charts)}"
                    })
        
        context['kpis'] = kpis
        context['viz_charts'] = viz_charts
        context['row_count'] = len(last_df)
    
    return render_template('home.html', **context)

@app.route('/connect', methods=['GET', 'POST'])
def connect():
    """Connect to Hudi table."""
    global spark_session, table_loaded
    
    if request.method == 'POST':
        hudi_path = request.form.get('hudi_path', DEFAULT_HUDI_PATH)
        table_name_param = request.form.get('table_name', DEFAULT_TABLE_NAME)
        
        try:
            if spark_session is None:
                spark_session = create_spark_session()
            
            if spark_session:
                success = load_hudi_table(spark_session, hudi_path, table_name_param)
                if success:
                    table_loaded = True
                    flash('Successfully connected to Hudi table!', 'success')
                else:
                    flash('Failed to load Hudi table.', 'error')
            else:
                flash('Failed to create Spark session.', 'error')
        except Exception as e:
            flash(f'Connection error: {str(e)}', 'error')
        
        return redirect(url_for('home'))
    
    return render_template('connect.html', 
                         default_hudi_path=DEFAULT_HUDI_PATH,
                         default_table_name=DEFAULT_TABLE_NAME)

@app.route('/disconnect')
def disconnect():
    """Disconnect from Hudi table."""
    global spark_session, table_loaded
    
    if spark_session:
        spark_session.stop()
        spark_session = None
    
    table_loaded = False
    flash('Disconnected successfully.', 'info')
    return redirect(url_for('home'))

@app.route('/data-explorer')
def data_explorer():
    """Data explorer page."""
    if not table_loaded:
        flash('Please connect to a Hudi dataset first.', 'warning')
        return redirect(url_for('connect'))
    
    context = {
        'app_title': APP_TITLE,
        'table_loaded': table_loaded,
        'table_name': table_name,
        'columns': last_df.columns.tolist() if last_df is not None else [],
        'data_preview': last_df.head(10).to_html(classes='table table-striped') if last_df is not None else None,
        'row_count': len(last_df) if last_df is not None else 0,
        'column_count': len(last_df.columns) if last_df is not None else 0
    }
    
    return render_template('data_explorer.html', **context)

@app.route('/column-analysis/<column_name>')
def column_analysis(column_name):
    """Analyze a specific column."""
    if not table_loaded or last_df is None:
        return jsonify({'error': 'No data loaded'})
    
    if column_name not in last_df.columns:
        return jsonify({'error': 'Column not found'})
    
    col_data = last_df[column_name]
    analysis = {
        'column': column_name,
        'data_type': str(col_data.dtype),
        'null_count': int(col_data.isnull().sum()),
        'null_percentage': float((col_data.isnull().sum() / len(col_data)) * 100),
        'unique_count': int(col_data.nunique())
    }
    
    # Add type-specific analysis
    if pd.api.types.is_numeric_dtype(col_data):
        stats = col_data.describe()
        analysis.update({
            'min': float(stats['min']),
            'max': float(stats['max']),
            'mean': float(stats['mean']),
            'median': float(stats['50%']),
            'std': float(stats['std'])
        })
        
        # Create histogram
        fig = px.histogram(last_df, x=column_name, nbins=20, color_discrete_sequence=['#0078D4'])
        analysis['chart'] = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        
    elif pd.api.types.is_string_dtype(col_data):
        value_counts = col_data.value_counts().head(10)
        analysis['top_values'] = value_counts.to_dict()
        
        # Create bar chart
        value_counts_df = value_counts.reset_index()
        value_counts_df.columns = [column_name, 'Count']
        fig = px.bar(value_counts_df, x=column_name, y='Count', color_discrete_sequence=['#0078D4'])
        analysis['chart'] = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    
    return jsonify(analysis)

@app.route('/sql-query', methods=['GET', 'POST'])
def sql_query():
    """SQL query page."""
    if not table_loaded:
        flash('Please connect to a Hudi dataset first.', 'warning')
        return redirect(url_for('connect'))
    
    context = {
        'app_title': APP_TITLE,
        'table_loaded': table_loaded,
        'table_name': table_name,
        'query_history': query_history,
        'saved_views': saved_views,
        'columns': last_df.columns.tolist() if last_df is not None else []
    }
    
    if request.method == 'POST':
        query = request.form.get('query', '').strip()
        action = request.form.get('action', 'execute')
        
        if action == 'execute' and query:
            result_df, execution_time, error = execute_query(query)
            
            if error:
                context['error'] = error
            else:
                context['query_result'] = result_df.head(MAX_ROWS_DISPLAY).to_html(classes='table table-striped')
                context['execution_time'] = execution_time
                context['result_count'] = len(result_df)
                context['query'] = query
                
                # Create visualization options
                if len(result_df) > 0:
                    numeric_cols = result_df.select_dtypes(include=['number']).columns.tolist()
                    context['numeric_columns'] = numeric_cols
                    context['all_columns'] = result_df.columns.tolist()
        
        elif action == 'save' and query:
            query_name = request.form.get('query_name', '').strip()
            if query_name:
                saved_views[query_name] = query
                flash(f'Query "{query_name}" saved successfully!', 'success')
            else:
                flash('Please provide a name for the query.', 'error')
    
    return render_template('sql_query.html', **context)

@app.route('/execute-saved-query/<query_name>')
def execute_saved_query(query_name):
    """Execute a saved query."""
    if query_name not in saved_views:
        flash('Saved query not found.', 'error')
        return redirect(url_for('sql_query'))
    
    query = saved_views[query_name]
    result_df, execution_time, error = execute_query(query)
    
    context = {
        'app_title': APP_TITLE,
        'table_loaded': table_loaded,
        'table_name': table_name,
        'query_history': query_history,
        'saved_views': saved_views,
        'columns': last_df.columns.tolist() if last_df is not None else [],
        'query': query
    }
    
    if error:
        context['error'] = error
        flash(f'Query execution failed: {error}', 'error')
    else:
        context['query_result'] = result_df.head(MAX_ROWS_DISPLAY).to_html(classes='table table-striped')
        context['execution_time'] = execution_time
        context['result_count'] = len(result_df)
        flash(f'Query executed successfully in {execution_time:.2f} seconds.', 'success')
    
    return render_template('sql_query.html', **context)

@app.route('/analytics-dashboard')
def analytics_dashboard():
    """Analytics dashboard page."""
    if not table_loaded:
        flash('Please connect to a Hudi dataset first.', 'warning')
        return redirect(url_for('connect'))
    
    # Generate charts based on dashboard configuration
    kpis = []
    viz_charts = []
    
    for chart in dashboard_config["charts"]:
        if chart["type"] == "kpi":
            value = calculate_kpi_value(chart, last_df)
            formatted_value = format_kpi_value(value)
            kpis.append({
                'title': chart["title"],
                'value': formatted_value
            })
        else:
            chart_json = create_chart_json(chart, last_df)
            if chart_json:
                viz_charts.append({
                    'title': chart["title"],
                    'chart_json': chart_json,
                    'chart_id': f"chart_{len(viz_charts)}",
                    'type': chart["type"]
                })
    
    context = {
        'app_title': APP_TITLE,
        'table_loaded': table_loaded,
        'table_name': table_name,
        'kpis': kpis,
        'viz_charts': viz_charts,
        'columns': last_df.columns.tolist() if last_df is not None else [],
        'numeric_columns': last_df.select_dtypes(include=['number']).columns.tolist() if last_df is not None else []
    }
    
    return render_template('analytics_dashboard.html', **context)

@app.route('/add-chart', methods=['POST'])
def add_chart():
    """Add a new chart to the dashboard."""
    chart_type = request.form.get('chart_type')
    chart_title = request.form.get('chart_title')
    
    if not chart_title:
        flash('Chart title is required.', 'error')
        return redirect(url_for('analytics_dashboard'))
    
    chart_config = {"title": chart_title}
    
    if chart_type == "kpi":
        chart_config.update({
            "type": "kpi",
            "metric": request.form.get('metric_type'),
            "column": request.form.get('metric_column') if request.form.get('metric_column') != 'None' else None
        })
    elif chart_type in ["bar", "line"]:
        chart_config.update({
            "type": chart_type,
            "x_col": request.form.get('x_column'),
            "y_col": request.form.get('y_column'),
            "limit": int(request.form.get('limit', 10))
        })
    elif chart_type == "pie":
        chart_config.update({
            "type": "pie",
            "names_col": request.form.get('names_column'),
            "values_col": request.form.get('values_column')
        })
    elif chart_type == "scatter":
        chart_config.update({
            "type": "scatter",
            "x_col": request.form.get('x_column'),
            "y_col": request.form.get('y_column'),
            "color_col": request.form.get('color_column') if request.form.get('color_column') != 'None' else None
        })
    
    dashboard_config["charts"].append(chart_config)
    flash(f'Chart "{chart_title}" added to dashboard!', 'success')
    
    return redirect(url_for('analytics_dashboard'))

@app.route('/remove-chart/<int:chart_index>')
def remove_chart(chart_index):
    """Remove a chart from the dashboard."""
    if 0 <= chart_index < len(dashboard_config["charts"]):
        removed_chart = dashboard_config["charts"].pop(chart_index)
        flash(f'Chart "{removed_chart["title"]}" removed from dashboard.', 'success')
    else:
        flash('Chart not found.', 'error')
    
    return redirect(url_for('analytics_dashboard'))

@app.route('/download-csv')
def download_csv():
    """Download query results as CSV."""
    if last_df is None:
        flash('No data available for download.', 'error')
        return redirect(url_for('home'))
    
    output = io.StringIO()
    last_df.to_csv(output, index=False)
    output.seek(0)
    
    return send_file(
        io.BytesIO(output.getvalue().encode()),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'query_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    )

@app.route('/performance-metrics')
def performance_metrics():
    """Get current performance metrics."""
    metrics = {}
    
    if last_df is not None:
        memory_usage = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
        data_size = len(last_df) * len(last_df.columns) * 8 / 1024 / 1024
        
        metrics = {
            'memory_usage': f"{memory_usage:.1f} MB",
            'data_processed': f"{data_size:.1f} MB",
            'spark_tasks': "12 completed",  # Mock data
            'last_updated': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    
    return jsonify(metrics)

# ----- Error Handlers -----
@app.errorhandler(404)
def not_found_error(error):
    return render_template('error.html', 
                         error_code=404, 
                         error_message="Page not found"), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html', 
                         error_code=500, 
                         error_message="Internal server error"), 500

# ----- Main Application Entry Point -----
if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    if not os.path.exists('templates'):
        os.makedirs('templates')
    if not os.path.exists('static'):
        os.makedirs('static')
    
    app.run(debug=True, host='0.0.0.0', port=5000)