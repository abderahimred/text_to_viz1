import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI
import os
from io import StringIO
import json

# Set page config
st.set_page_config(
    page_title="AI Dashboard Generator",
    page_icon="📊",
    layout="wide"
)

# Initialize OpenAI
def initialize_openai():
    if 'openai_api_key' not in st.session_state:
        st.session_state.openai_api_key = os.getenv('OPENAI_API_KEY')
    
    if st.session_state.openai_api_key:
        return OpenAI(api_key=st.session_state.openai_api_key)
    return None

# Function to analyze CSV and generate suggestions
def analyze_csv_with_ai(df, user_request=""):
    client = initialize_openai()
    if not client:
        return None, None
    
    # Create a comprehensive summary of the dataframe
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime']).columns.tolist()
    
    # Get basic statistics for numeric columns
    numeric_stats = {}
    for col in numeric_cols:
        numeric_stats[col] = {
            'mean': df[col].mean(),
            'std': df[col].std(),
            'min': df[col].min(),
            'max': df[col].max(),
            'unique_count': df[col].nunique()
        }
    
    # Get unique values for categorical columns
    categorical_stats = {}
    for col in categorical_cols:
        categorical_stats[col] = {
            'unique_count': df[col].nunique(),
            'top_values': df[col].value_counts().head(5).to_dict()
        }
    
    df_summary = {
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'shape': df.shape,
        'numeric_columns': numeric_cols,
        'categorical_columns': categorical_cols,
        'datetime_columns': datetime_cols,
        'numeric_stats': numeric_stats,
        'categorical_stats': categorical_stats,
        'sample_data': df.head(3).to_dict()
    }
    
    prompt = f"""
    Create a dashboard based on this user request: "{user_request}"
    
    Data: {json.dumps(df_summary, default=str)}
    
    Generate 3 KPIs and 4 visualizations that match the user's request. Focus on business insights and interesting patterns.
    
    Return ONLY this JSON format (no other text):
    {{
        "kpis": [
            {{"name": "KPI Name", "description": "Description", "calculation": "mean", "column": "column_name"}},
            {{"name": "KPI Name", "description": "Description", "calculation": "sum", "column": "column_name"}},
            {{"name": "KPI Name", "description": "Description", "calculation": "count", "column": "column_name"}}
        ],
        "visualizations": [
            {{"title": "Chart Title", "type": "bar", "description": "Description", "x_column": "column_name", "y_column": "column_name", "color_column": "column_name"}},
            {{"title": "Chart Title", "type": "line", "description": "Description", "x_column": "column_name", "y_column": "column_name", "color_column": "column_name"}},
            {{"title": "Chart Title", "type": "scatter", "description": "Description", "x_column": "column_name", "y_column": "column_name", "color_column": "column_name"}},
            {{"title": "Chart Title", "type": "histogram", "description": "Description", "x_column": "column_name", "y_column": "column_name", "color_column": "column_name"}}
        ]
    }}
    
    Chart types: bar, line, scatter, pie, histogram, box, heatmap
    Calculations: mean, sum, count, max, min, median, std
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": "You are a data analyst. Always respond with valid JSON only. No explanations, no markdown, no additional text."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=2000,
            temperature=0.1
        )
        
        content = response.choices[0].message.content
        if not content or content.strip() == "":
            st.error("❌ AI returned empty response. Please try again.")
            return None, None
            
        # Try to parse JSON with multiple strategies
        result = None
        
        # Strategy 1: Direct JSON parsing
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            # Strategy 2: Extract JSON from markdown code blocks
            import re
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
            if json_match:
                try:
                    result = json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass
            
            # Strategy 3: Find JSON object in the text
            if not result:
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    try:
                        result = json.loads(json_match.group(0))
                    except json.JSONDecodeError:
                        pass
        
        if not result:
            st.error(f"❌ AI returned invalid JSON. Raw response: {content[:300]}...")
            st.warning("🔄 Using fallback suggestions instead...")
            return None, None
        
        kpis = result.get('kpis', [])
        visualizations = result.get('visualizations', [])
        
        if not kpis and not visualizations:
            st.error("❌ AI didn't generate any KPIs or visualizations.")
            return None, None
            
        return kpis, visualizations
        
    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg or "invalid_api_key" in error_msg:
            st.error("❌ Invalid API Key! Please check your OpenAI API key in the sidebar.")
            st.info("💡 Get your API key from: https://platform.openai.com/account/api-keys")
        elif "insufficient_quota" in error_msg:
            st.error("❌ Insufficient API credits. Please add credits to your OpenAI account.")
        else:
            st.error(f"❌ OpenAI API Error: {error_msg}")
        return None, None

# Fallback function to create basic visualizations if AI fails
def create_fallback_suggestions(df):
    """Create basic KPIs and visualizations as fallback when AI fails"""
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Create basic KPIs
    kpis = []
    if numeric_cols:
        for i, col in enumerate(numeric_cols[:3]):
            kpis.append({
                "name": f"Average {col.title()}",
                "description": f"Mean value of {col}",
                "calculation": "mean",
                "column": col
            })
    
    # Create basic visualizations
    visualizations = []
    
    # Bar chart for categorical data
    if categorical_cols and numeric_cols:
        viz = {
            "title": f"Distribution by {categorical_cols[0]}",
            "type": "bar",
            "description": f"Shows distribution across {categorical_cols[0]} categories",
            "x_column": categorical_cols[0],
            "y_column": numeric_cols[0],
            "color_column": None
        }
        visualizations.append(viz)
    
    # Histogram for numeric data
    if numeric_cols:
        viz = {
            "title": f"Distribution of {numeric_cols[0]}",
            "type": "histogram",
            "description": f"Shows the distribution pattern of {numeric_cols[0]}",
            "x_column": numeric_cols[0],
            "y_column": None,
            "color_column": None
        }
        visualizations.append(viz)
    
    # Scatter plot if we have 2+ numeric columns
    if len(numeric_cols) >= 2:
        viz = {
            "title": f"{numeric_cols[0]} vs {numeric_cols[1]}",
            "type": "scatter",
            "description": f"Shows relationship between {numeric_cols[0]} and {numeric_cols[1]}",
            "x_column": numeric_cols[0],
            "y_column": numeric_cols[1],
            "color_column": categorical_cols[0] if categorical_cols else None
        }
        visualizations.append(viz)
    
    # Line chart if we have date/time data
    datetime_cols = df.select_dtypes(include=['datetime']).columns.tolist()
    if datetime_cols and numeric_cols:
        viz = {
            "title": f"{numeric_cols[0]} Over Time",
            "type": "line",
            "description": f"Shows trend of {numeric_cols[0]} over time",
            "x_column": datetime_cols[0],
            "y_column": numeric_cols[0],
            "color_column": categorical_cols[0] if categorical_cols else None
        }
        visualizations.append(viz)
    
    return kpis[:3], visualizations[:4]

# Function to process individual KPI request
def process_kpi_request(df, user_request, client):
    """Process a single KPI request using AI"""
    try:
        prompt = f"""
        Create a KPI based on this request: "{user_request}"
        
        Available columns: {list(df.columns)}
        Data types: {dict(df.dtypes)}
        
        Return ONLY this JSON format:
        {{"name": "KPI Name", "description": "Description", "calculation": "mean", "column": "column_name"}}
        
        Available calculations: mean, sum, count, max, min, median, std
        """
        
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": "You are a data analyst. Always respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.1
        )
        
        content = response.choices[0].message.content
        if not content or content.strip() == "":
            st.warning(f"AI returned empty response for KPI: {user_request}")
            return create_fallback_kpi(df, user_request)
        
        # Try to parse JSON with multiple strategies
        result = None
        
        # Strategy 1: Direct JSON parsing
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            # Strategy 2: Extract JSON from markdown code blocks
            import re
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
            if json_match:
                try:
                    result = json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass
            
            # Strategy 3: Find JSON object in the text
            if not result:
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    try:
                        result = json.loads(json_match.group(0))
                    except json.JSONDecodeError:
                        pass
        
        if not result:
            st.warning(f"Could not parse AI response for KPI: {user_request}")
            return create_fallback_kpi(df, user_request)
        
        return result
        
    except Exception as e:
        st.warning(f"Error processing KPI request: {str(e)}")
        return create_fallback_kpi(df, user_request)

# Function to create fallback KPI
def create_fallback_kpi(df, user_request):
    """Create a basic KPI when AI fails"""
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    if numeric_cols:
        return {
            "name": f"KPI: {user_request[:30]}...",
            "description": f"Based on {user_request}",
            "calculation": "mean",
            "column": numeric_cols[0]
        }
    return None

# Function to process individual visualization request
def process_viz_request(df, user_request, client):
    """Process a single visualization request using AI"""
    try:
        prompt = f"""
        Create a visualization based on this request: "{user_request}"
        
        Available columns: {list(df.columns)}
        Data types: {dict(df.dtypes)}
        
        Return ONLY this JSON format:
        {{"title": "Chart Title", "type": "bar", "description": "Description", "x_column": "column_name", "y_column": "column_name", "color_column": "column_name"}}
        
        Available chart types: bar, line, scatter, pie, histogram, box, heatmap
        """
        
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": "You are a data analyst. Always respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.1
        )
        
        content = response.choices[0].message.content
        if not content or content.strip() == "":
            st.warning(f"AI returned empty response for visualization: {user_request}")
            return create_fallback_viz(df, user_request)
        
        # Try to parse JSON with multiple strategies
        result = None
        
        # Strategy 1: Direct JSON parsing
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            # Strategy 2: Extract JSON from markdown code blocks
            import re
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
            if json_match:
                try:
                    result = json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass
            
            # Strategy 3: Find JSON object in the text
            if not result:
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    try:
                        result = json.loads(json_match.group(0))
                    except json.JSONDecodeError:
                        pass
        
        if not result:
            st.warning(f"Could not parse AI response for visualization: {user_request}")
            return create_fallback_viz(df, user_request)
        
        return result
        
    except Exception as e:
        st.warning(f"Error processing visualization request: {str(e)}")
        return create_fallback_viz(df, user_request)

# Function to create fallback visualization
def create_fallback_viz(df, user_request):
    """Create a basic visualization when AI fails"""
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    if numeric_cols and categorical_cols:
        return {
            "title": f"Chart: {user_request[:30]}...",
            "type": "bar",
            "description": f"Based on {user_request}",
            "x_column": categorical_cols[0],
            "y_column": numeric_cols[0],
            "color_column": None
        }
    elif numeric_cols:
        return {
            "title": f"Chart: {user_request[:30]}...",
            "type": "histogram",
            "description": f"Based on {user_request}",
            "x_column": numeric_cols[0],
            "y_column": None,
            "color_column": None
        }
    return None

# Function to calculate KPI value
def calculate_kpi(df, kpi):
    try:
        column = kpi.get('column')
        if not column or column not in df.columns:
            return "N/A"
            
        if kpi['calculation'] == 'mean':
            return round(df[column].mean(), 2)
        elif kpi['calculation'] == 'sum':
            return round(df[column].sum(), 2)
        elif kpi['calculation'] == 'count':
            return len(df)
        elif kpi['calculation'] == 'max':
            return round(df[column].max(), 2)
        elif kpi['calculation'] == 'min':
            return round(df[column].min(), 2)
        elif kpi['calculation'] == 'median':
            return round(df[column].median(), 2)
        elif kpi['calculation'] == 'std':
            return round(df[column].std(), 2)
        else:
            return "N/A"
    except:
        return "N/A"

# Function to create visualization
def create_visualization(df, viz_config):
    try:
        chart_type = viz_config['type']
        title = viz_config['title']
        x_col = viz_config.get('x_column')
        y_col = viz_config.get('y_column')
        color_col = viz_config.get('color_column')
        
        # Validate columns exist
        if x_col and x_col not in df.columns:
            st.warning(f"Column '{x_col}' not found in data")
            return None
        if y_col and y_col not in df.columns:
            st.warning(f"Column '{y_col}' not found in data")
            return None
        if color_col and color_col not in df.columns:
            st.warning(f"Column '{color_col}' not found in data")
            return None
        
        if chart_type == 'bar':
            if color_col:
                fig = px.bar(df, x=x_col, y=y_col, color=color_col, title=title,
                           color_discrete_sequence=px.colors.qualitative.Set3)
            else:
                fig = px.bar(df, x=x_col, y=y_col, title=title,
                           color_discrete_sequence=px.colors.qualitative.Set3)
        elif chart_type == 'line':
            if color_col:
                fig = px.line(df, x=x_col, y=y_col, color=color_col, title=title,
                            color_discrete_sequence=px.colors.qualitative.Set1)
            else:
                fig = px.line(df, x=x_col, y=y_col, title=title,
                            color_discrete_sequence=px.colors.qualitative.Set1)
        elif chart_type == 'scatter':
            if color_col:
                fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=title,
                               color_discrete_sequence=px.colors.qualitative.Set2)
            else:
                fig = px.scatter(df, x=x_col, y=y_col, title=title,
                               color_discrete_sequence=px.colors.qualitative.Set2)
        elif chart_type == 'pie':
            fig = px.pie(df, names=x_col, values=y_col, title=title,
                        color_discrete_sequence=px.colors.qualitative.Pastel)
        elif chart_type == 'histogram':
            fig = px.histogram(df, x=x_col, title=title,
                             color_discrete_sequence=px.colors.qualitative.Set3)
        elif chart_type == 'box':
            if color_col:
                fig = px.box(df, x=x_col, y=y_col, color=color_col, title=title)
            else:
                fig = px.box(df, x=x_col, y=y_col, title=title)
        elif chart_type == 'heatmap':
            if x_col and y_col and color_col:
                pivot_df = df.pivot_table(values=y_col, index=x_col, columns=color_col, aggfunc='mean')
                fig = px.imshow(pivot_df, title=title)
            else:
                # Create correlation heatmap if no specific columns
                numeric_df = df.select_dtypes(include=['number'])
                if len(numeric_df.columns) > 1:
                    corr_matrix = numeric_df.corr()
                    fig = px.imshow(corr_matrix, title=title)
                else:
                    return None
        else:
            return None
            
        fig.update_layout(
            height=450,
            title_font_size=18,
            title_x=0.5,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family="Arial, sans-serif", size=12),
            margin=dict(l=50, r=50, t=80, b=50)
        )
        
        # Add advanced styling
        if chart_type in ['bar', 'line', 'scatter']:
            fig.update_traces(
                marker=dict(size=8, line=dict(width=1, color='white')),
                line=dict(width=3),
                selector=dict(type='scatter')
            )
        
        if chart_type == 'bar':
            fig.update_layout(
                xaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray'),
                yaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray')
            )
        
        if chart_type == 'line':
            fig.update_layout(
                xaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray'),
                yaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray')
            )
        return fig
    except Exception as e:
        st.error(f"Error creating visualization '{title}': {str(e)}")
        return None

# Main app
def main():
    st.title("📊 Dashboard Generator")
    st.markdown("Upload a CSV file and configure your dashboard with 3 KPIs and 5 visualizations!")
    
    # Initialize session state
    if 'selected_kpis' not in st.session_state:
        st.session_state.selected_kpis = []
    if 'selected_visualizations' not in st.session_state:
        st.session_state.selected_visualizations = []
    if 'show_suggestions' not in st.session_state:
        st.session_state.show_suggestions = False
    
    # Sidebar for API key
    with st.sidebar:
        st.header("🔑 OpenAI API Key")
        api_key = st.text_input("Enter your OpenAI API Key", type="password", 
                               value=st.session_state.get('openai_api_key', ''),
                               placeholder="sk-...")
        
        if api_key:
            st.session_state.openai_api_key = api_key
            os.environ['OPENAI_API_KEY'] = api_key
            
            # Validate API key format
            if not api_key.startswith('sk-'):
                st.warning("⚠️ API key should start with 'sk-'")
            elif len(api_key) < 20:
                st.warning("⚠️ API key seems too short")
            else:
                st.success("✅ API key format looks correct")
        
        st.markdown("### 🔗 Get Your API Key")
        st.markdown("""
        1. Go to [OpenAI Platform](https://platform.openai.com/account/api-keys)
        2. Sign in or create an account
        3. Click "Create new secret key"
        4. Copy the key (starts with 'sk-')
        5. Paste it above
        """)
        
        st.markdown("---")
        st.markdown("### 📋 Instructions")
        st.markdown("""
        1. Upload your CSV file
        2. Write one sentence for each of the 8 components
        3. Click "Generate Dashboard"
        4. AI creates your custom dashboard!
        """)
    
    # File upload
    st.header("📁 Upload CSV File")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! Shape: {df.shape}")
            
            # Show data preview
            with st.expander("📋 Data Preview", expanded=False):
                st.dataframe(df.head(10))
                st.write(f"**Columns:** {', '.join(df.columns.tolist())}")
                st.write(f"**Data Types:** {dict(df.dtypes)}")
        except Exception as e:
            st.error(f"Error reading CSV file: {str(e)}")
            st.stop()
    
    # Dashboard Configuration Section
    if uploaded_file is not None:
        st.header("💭 Describe Your Dashboard Components")
        st.markdown("Write one sentence for each component you want in your dashboard.")
        
        # Initialize session state for user inputs
        if 'dashboard_inputs' not in st.session_state:
            st.session_state.dashboard_inputs = ["" for _ in range(8)]
        
        # 8 Input Fields Layout
        st.subheader("📊 Dashboard Components")
        
        # Row 1: KPIs (3 fields)
        st.markdown("**📈 Key Performance Indicators**")
        kpi_cols = st.columns(3)
        
        for i in range(3):
            with kpi_cols[i]:
                st.session_state.dashboard_inputs[i] = st.text_input(
                    f"KPI {i+1}", 
                    value=st.session_state.dashboard_inputs[i],
                    key=f"kpi_{i}",
                    placeholder="e.g., Show total revenue from sales column"
                )
        
        # Row 2: Visualizations (5 fields)
        st.markdown("**📊 Visualizations**")
        viz_cols = st.columns(5)
        
        for i in range(5):
            with viz_cols[i]:
                st.session_state.dashboard_inputs[i+3] = st.text_input(
                    f"Chart {i+1}", 
                    value=st.session_state.dashboard_inputs[i+3],
                    key=f"viz_{i}",
                    placeholder="e.g., Bar chart of sales by product"
                )
        
        # Generate Dashboard Button
        st.markdown("---")
        if st.button("🚀 Generate Dashboard", type="primary", use_container_width=True):
            # Validate inputs
            empty_inputs = [i+1 for i, input_text in enumerate(st.session_state.dashboard_inputs) if not input_text.strip()]
            
            if empty_inputs:
                st.error(f"❌ Please fill in all 8 components!")
                st.error(f"Missing: {empty_inputs}")
                return
            
            # Initialize OpenAI
            client = initialize_openai()
            if not client:
                st.error("❌ Please enter your OpenAI API key in the sidebar")
                return
            
            with st.spinner("🤖 AI is processing your requests and creating your dashboard..."):
                # Process each input with AI
                kpis = []
                visualizations = []
                
                # Process KPIs
                for i in range(3):
                    if st.session_state.dashboard_inputs[i].strip():
                        kpi_result = process_kpi_request(df, st.session_state.dashboard_inputs[i], client)
                        if kpi_result:
                            kpis.append(kpi_result)
                
                # Process Visualizations
                for i in range(5):
                    if st.session_state.dashboard_inputs[i+3].strip():
                        viz_result = process_viz_request(df, st.session_state.dashboard_inputs[i+3], client)
                        if viz_result:
                            visualizations.append(viz_result)
            
            # Generate Dashboard
            st.header("📊 Your Dashboard")
            
            # Display KPIs
            if kpis:
                st.subheader("📈 Key Performance Indicators")
                kpi_display_cols = st.columns(len(kpis))
                
                for i, kpi in enumerate(kpis):
                    with kpi_display_cols[i]:
                        kpi_value = calculate_kpi(df, kpi)
                        st.metric(
                            label=kpi['name'],
                            value=kpi_value,
                            delta=None
                        )
                        st.caption(kpi.get('description', ''))
            
            # Display Visualizations
            if visualizations:
                st.subheader("📊 Visualizations")
                viz_display_cols = st.columns(2)
                
                for i, viz in enumerate(visualizations):
                    col_idx = i % 2
                    with viz_display_cols[col_idx]:
                        st.subheader(viz['title'])
                        st.write(viz.get('description', ''))
                        
                        fig = create_visualization(df, viz)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.error(f"Could not create visualization: {viz['title']}")
            
            # Success message
            st.success("🎉 Dashboard generated successfully!")
            
            # Download option
            if st.button("💾 Download Dashboard as HTML"):
                st.info("HTML download feature coming soon!")

if __name__ == "__main__":
    main()
