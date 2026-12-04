import React, { createContext, useContext, useState } from 'react';

interface UploadContextValue {
  selectedFile: File | null;
  videoDuration: number | null;
  setSelectedFile: (file: File | null, duration?: number | null) => void;
  clearUpload: () => void;
}

const UploadContext = createContext<UploadContextValue | null>(null);

export const UploadProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [selectedFile, setSelectedFileState] = useState<File | null>(null);
  const [videoDuration, setVideoDuration] = useState<number | null>(null);

  const setSelectedFile = (file: File | null, duration: number | null = null) => {
    setSelectedFileState(file);
    setVideoDuration(duration);
  };

  const clearUpload = () => {
    setSelectedFileState(null);
    setVideoDuration(null);
  };

  return (
    <UploadContext.Provider
      value={{
        selectedFile,
        videoDuration,
        setSelectedFile,
        clearUpload,
      }}
    >
      {children}
    </UploadContext.Provider>
  );
};

export const useUpload = () => {
  const context = useContext(UploadContext);
  if (!context) {
    throw new Error('useUpload must be used within an UploadProvider');
  }
  return context;
};
