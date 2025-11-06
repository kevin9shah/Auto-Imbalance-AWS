import { API_BASE } from '../config';

import React, { useCallback, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import styled, { keyframes } from 'styled-components';
import axios from 'axios';

const glowAnimation = keyframes`
  0% {
    box-shadow: 0 0 5px #61dafb, 0 0 10px #61dafb, 0 0 15px #61dafb;
  }
  50% {
    box-shadow: 0 0 10px #61dafb, 0 0 20px #61dafb, 0 0 30px #61dafb;
  }
  100% {
    box-shadow: 0 0 5px #61dafb, 0 0 10px #61dafb, 0 0 15px #61dafb;
  }
`;

const DropzoneContainer = styled.div`
  border: 2px dashed #61dafb;
  border-radius: 15px;
  padding: 2rem;
  text-align: center;
  cursor: pointer;
  transition: all 0.3s ease;
  margin: 2rem auto;
  width: 60%;
  background: rgba(97, 218, 251, 0.05);
  backdrop-filter: blur(5px);
  position: relative;
  overflow: hidden;

  &:hover {
    border-color: #fff;
    animation: ${glowAnimation} 2s infinite;
    transform: scale(1.02);
  }

  &:before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: linear-gradient(
      45deg,
      transparent,
      rgba(97, 218, 251, 0.1),
      transparent
    );
    transform: rotate(45deg);
    animation: shine 3s infinite;
  }

  @keyframes shine {
    0% {
      transform: translateX(-100%) rotate(45deg);
    }
    100% {
      transform: translateX(100%) rotate(45deg);
    }
  }
`;

const MethodSelect = styled.select`
  background: rgba(97, 218, 251, 0.1);
  border: 1px solid #61dafb;
  border-radius: 5px;
  color: #fff;
  padding: 0.5rem;
  margin-top: 1rem;
  cursor: pointer;
  transition: all 0.3s ease;

  &:hover {
    background: rgba(97, 218, 251, 0.2);
  }

  option {
    background: #1a1a1a;
  }
`;

const Error = styled.div`
  color: #ff6b6b;
  margin-top: 1rem;
  font-size: 0.9rem;
`;

function Dropzone({ setResults }) {
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [method, setMethod] = useState('smote');

  const onDrop = useCallback(
    async (acceptedFiles) => {
      const file = acceptedFiles[0];

      // Validate file type
      if (!file.name.endsWith('.csv')) {
        setError('Please upload a CSV file');
        return;
      }

      // Validate file size (10MB)
      if (file.size > 10 * 1024 * 1024) {
        setError('File size must be less than 10MB');
        return;
      }

      setError('');
      setLoading(true);
      const formData = new FormData();
      formData.append('file', file);
      formData.append('method', method);


      try {
        const response = await axios.post(`${API_BASE}/api/balance/`, formData, {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
          timeout: 120000,
        });

        if (response.data.success) {
          setResults(response.data);
          setError('');
        } else {
          setError(response.data.error || 'Failed to process the dataset');
        }
      } catch (error) {
        if (error.code === 'ECONNREFUSED') {
          setError('Cannot connect to server. Please ensure the backend server is running.');
        } else if (error.code === 'ECONNABORTED') {
          setError('Request timed out. Please try again with a smaller file.');
        } else if (error.response) {
          // Server responded with error
          setError(error.response.data?.error || `Server error: ${error.response.status}`);
        } else if (error.request) {
          // Request made but no response
          setError('No response from server. Please check if the server is running.');
        } else {
          setError('Error uploading file: ' + (error.message || 'Please try again'));
        }
        console.error('Upload error details:', {
          message: error.message,
          code: error.code,
          response: error.response?.data,
          status: error.response?.status
        });
      } finally {
        setLoading(false);
      }
    },
    [setResults, method]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'text/csv': ['.csv'],
    },
    multiple: false
  });

  return (
    <>
      <DropzoneContainer {...getRootProps()}>
        <input {...getInputProps()} />
        {loading ? (
          <p>Processing dataset...</p>
        ) : isDragActive ? (
          <p>Drop the CSV file here...</p>
        ) : (
          <>
            <p>Drag 'n' drop a CSV file here, or click to select a file</p>
            <p style={{ fontSize: '0.8rem', marginTop: '0.5rem', color: '#61dafb' }}>
              Maximum file size: 10MB
            </p>
          </>
        )}
        <MethodSelect value={method} onChange={(e) => setMethod(e.target.value)} onClick={(e) => e.stopPropagation()}>
          <option value="smote">SMOTE</option>
          <option value="adasyn">ADASYN</option>
          <option value="random_under">Random Under-sampling</option>
        </MethodSelect>
      </DropzoneContainer>
      {error && <Error>{error}</Error>}
    </>
  );
}

export default Dropzone;
