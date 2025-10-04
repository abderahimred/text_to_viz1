# AI Dashboard Generator

A Streamlit application that uses OpenAI's API to generate interactive dashboards from CSV data. Users can upload CSV files, describe their visualization needs, and get AI-generated KPIs and charts.

## Features

- 📁 **CSV File Upload**: Upload any CSV file for analysis
- 🤖 **AI-Powered Analysis**: Uses OpenAI GPT-4 to analyze data and suggest visualizations
- 📊 **3 KPIs**: Automatically generates 3 key performance indicators
- 📈 **4 Visualizations**: Creates 4 different chart types based on your data
- 🎨 **Interactive Charts**: Built with Plotly for interactive visualizations
- 🔑 **Secure API**: Enter your OpenAI API key securely
- 🚀 **Advanced Insights**: GPT-4 provides more sophisticated and interesting visualizations

## Installation

1. Clone or download this repository
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Get your OpenAI API key from [OpenAI Platform](https://platform.openai.com/api-keys)
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Open your browser to the URL shown in the terminal (usually `http://localhost:8501`)
4. Enter your OpenAI API key in the sidebar
5. Upload a CSV file
6. Describe what visualizations you want
7. Click "Generate Dashboard" to see your AI-generated dashboard!

## Example CSV Files

The app works with any CSV file, but here are some examples that work well:

- Sales data with columns like: date, product, revenue, quantity
- Customer data with: customer_id, age, gender, purchase_amount
- Financial data with: date, category, amount, account
- Survey data with: respondent_id, question, rating, category

## Supported Chart Types

- Bar charts
- Line charts
- Scatter plots
- Pie charts
- Histograms
- Box plots
- Heatmaps

## Requirements

- Python 3.8+
- OpenAI API key
- Internet connection for AI analysis

## Troubleshooting

- **API Key Issues**: Make sure your OpenAI API key is valid and has sufficient credits
- **CSV Upload Issues**: Ensure your CSV file is properly formatted and not too large
- **Visualization Errors**: Some chart types may not work with certain data types - the AI will suggest alternatives

## License

This project is open source and available under the MIT License.
