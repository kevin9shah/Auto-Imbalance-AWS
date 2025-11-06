
import React from 'react';
import styled from 'styled-components';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

const ResultsContainer = styled.div`
  margin: 2rem auto;
  width: 80%;
`;

const DownloadButton = styled.button`
  background: linear-gradient(45deg, #61dafb, #2b6ed4);
  border: none;
  border-radius: 5px;
  padding: 0.8rem 1.5rem;
  color: white;
  cursor: pointer;
  transition: all 0.3s ease;
  margin: 2rem 0;
  font-size: 1rem;

  &:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(97, 218, 251, 0.3);
  }
`;

const Title = styled.h2`
  font-size: 2rem;
  text-align: center;
  color: #61dafb;
  text-shadow: 0 0 5px #61dafb, 0 0 10px #61dafb;
  margin-bottom: 2rem;
`;

const Table = styled.table`
  width: 100%;
  border-collapse: collapse;
  margin-bottom: 2rem;

  th,
  td {
    border: 1px solid #61dafb;
    padding: 0.8rem;
    text-align: center;
  }

  th {
    background-color: #1a1a3a;
  }
`;

const VisualizationContainer = styled.div`
  margin: 2rem 0;
  text-align: center;
`;

const VisualizationTitle = styled.h3`
  font-size: 1.5rem;
  color: #61dafb;
  text-shadow: 0 0 5px #61dafb;
  margin-bottom: 1rem;
`;

const VisualizationImage = styled.img`
  max-width: 100%;
  height: auto;
  border: 2px solid #61dafb;
  border-radius: 8px;
  box-shadow: 0 4px 8px rgba(97, 218, 251, 0.3);
  margin: 1rem 0;
`;

const VisualizationGrid = styled.div`
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
  gap: 2rem;
  margin: 2rem 0;
`;

function Results({ results }) {
  const { imbalanced_metrics, balanced_metrics, imbalanced_dist, balanced_dist, balanced_data, visualizations } = results;

  const chartData = Object.keys(imbalanced_dist).map((key) => ({
    name: key,
    imbalanced: imbalanced_dist[key],
    balanced: balanced_dist[key],
  }));

  const downloadBalancedData = () => {
    try {
      const data = JSON.parse(balanced_data);
      const csv = [data.columns.join(',')];
      data.data.forEach(row => {
        csv.push(row.join(','));
      });
      
      const blob = new Blob([csv.join('\n')], { type: 'text/csv' });
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.setAttribute('hidden', '');
      a.setAttribute('href', url);
      a.setAttribute('download', 'balanced_dataset.csv');
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    } catch (error) {
      console.error('Error downloading data:', error);
    }
  };

  return (
    <ResultsContainer>
      <Title>Model Performance Comparison</Title>
      <Table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Metric</th>
            <th>Imbalanced</th>
            <th>Balanced</th>
          </tr>
        </thead>
        <tbody>
          {['logistic', 'rf', 'svm'].map((model) => {
            const metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'];
            return metrics.map((metric) => (
              <tr key={`${model}-${metric}`}>
                {metric === 'accuracy' && <td rowSpan="5">{model === 'logistic' ? 'Logistic Regression' : model === 'rf' ? 'Random Forest' : 'SVM'}</td>}
                <td>{metric.replace('_', ' ').toUpperCase()}</td>
                <td>{imbalanced_metrics[`${model}_${metric}`]?.toFixed(4) || 'N/A'}</td>
                <td>{balanced_metrics[`${model}_${metric}`]?.toFixed(4) || 'N/A'}</td>
              </tr>
            ));
          })}
        </tbody>
      </Table>

      <Title>Class Distribution</Title>
      <ResponsiveContainer width="100%" height={400}>
        <BarChart data={chartData}>
          <CartesianGrid strokeDasharray="3 3" stroke="#333" />
          <XAxis dataKey="name" stroke="#61dafb" />
          <YAxis stroke="#61dafb" />
          <Tooltip
            contentStyle={{ backgroundColor: '#1a1a3a', border: '1px solid #61dafb' }}
            labelStyle={{ color: '#fff' }}
          />
          <Legend wrapperStyle={{ color: '#fff' }} />
          <Bar dataKey="imbalanced" fill="#8884d8" />
          <Bar dataKey="balanced" fill="#82ca9d" />
        </BarChart>
      </ResponsiveContainer>

      {/* Visualizations Section */}
      {visualizations && Object.keys(visualizations).length > 0 && (
        <>
          <Title>Advanced Visualizations</Title>
          <VisualizationGrid>
            {visualizations.class_distribution && (
              <VisualizationContainer>
                <VisualizationTitle>Class Distribution Comparison</VisualizationTitle>
                <VisualizationImage 
                  src={`data:image/png;base64,${visualizations.class_distribution}`}
                  alt="Class Distribution Comparison"
                />
              </VisualizationContainer>
            )}
            
            {visualizations.feature_importance && (
              <VisualizationContainer>
                <VisualizationTitle>Feature Importance (Top 10)</VisualizationTitle>
                <VisualizationImage 
                  src={`data:image/png;base64,${visualizations.feature_importance}`}
                  alt="Feature Importance"
                />
              </VisualizationContainer>
            )}
            
            {visualizations.roc_curves && (
              <VisualizationContainer>
                <VisualizationTitle>ROC Curves Comparison</VisualizationTitle>
                <VisualizationImage 
                  src={`data:image/png;base64,${visualizations.roc_curves}`}
                  alt="ROC Curves"
                />
              </VisualizationContainer>
            )}
            
            {visualizations.precision_recall_curves && (
              <VisualizationContainer>
                <VisualizationTitle>Precision-Recall Curves</VisualizationTitle>
                <VisualizationImage 
                  src={`data:image/png;base64,${visualizations.precision_recall_curves}`}
                  alt="Precision-Recall Curves"
                />
              </VisualizationContainer>
            )}
          </VisualizationGrid>
        </>
      )}

      <DownloadButton onClick={downloadBalancedData}>
        Download Balanced Dataset
      </DownloadButton>
    </ResultsContainer>
  );
}

export default Results;
