import React from 'react';
import { NicknamePage } from '../NicknamePage';

export const WebNicknamePreview: React.FC = () => {
  return (
    <NicknamePage
      previewMode={true}
      initialValue="안전운전123"
      initialValid={true}
    />
  );
};

export default WebNicknamePreview;
