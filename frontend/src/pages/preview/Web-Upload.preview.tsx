import React from 'react';
import { UploadPage } from '../UploadPage';

export const WebUploadPreview: React.FC = () => {
  return (
    <UploadPage
      previewMode={true}
      nickname="안전운전123"
      remainingCount={10}
    />
  );
};

export default WebUploadPreview;
