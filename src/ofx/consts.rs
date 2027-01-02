//! OFX string constants, as `&'static CStr` so they can be handed straight to
//! the C suites with `.as_ptr()` and compared against host-returned strings
//! with `.to_bytes()`.

use std::ffi::CStr;

// --- Suites -----------------------------------------------------------------

pub const SUITE_PROPERTY: &CStr = c"OfxPropertySuite";
pub const SUITE_IMAGE_EFFECT: &CStr = c"OfxImageEffectSuite";
pub const SUITE_PARAMETER: &CStr = c"OfxParameterSuite";
pub const SUITE_MULTI_THREAD: &CStr = c"OfxMultiThreadSuite";

pub const IMAGE_EFFECT_PLUGIN_API: &[u8] = b"OfxImageEffectPluginAPI\0";
pub const IMAGE_EFFECT_PLUGIN_API_VERSION: i32 = 1;

// --- Actions ----------------------------------------------------------------

pub const ACTION_LOAD: &[u8] = b"OfxActionLoad";
pub const ACTION_UNLOAD: &[u8] = b"OfxActionUnload";
pub const ACTION_DESCRIBE: &[u8] = b"OfxActionDescribe";
pub const ACTION_CREATE_INSTANCE: &[u8] = b"OfxActionCreateInstance";
pub const ACTION_DESTROY_INSTANCE: &[u8] = b"OfxActionDestroyInstance";
pub const ACTION_INSTANCE_CHANGED: &[u8] = b"OfxActionInstanceChanged";
pub const ACTION_PURGE_CACHES: &[u8] = b"OfxActionPurgeCaches";
pub const ACTION_SYNC_PRIVATE_DATA: &[u8] = b"OfxActionSyncPrivateData";
pub const ACTION_BEGIN_INSTANCE_CHANGED: &[u8] = b"OfxActionBeginInstanceChanged";
pub const ACTION_END_INSTANCE_CHANGED: &[u8] = b"OfxActionEndInstanceChanged";

pub const ACTION_DESCRIBE_IN_CONTEXT: &[u8] = b"OfxImageEffectActionDescribeInContext";
pub const ACTION_RENDER: &[u8] = b"OfxImageEffectActionRender";
pub const ACTION_BEGIN_SEQUENCE_RENDER: &[u8] = b"OfxImageEffectActionBeginSequenceRender";
pub const ACTION_END_SEQUENCE_RENDER: &[u8] = b"OfxImageEffectActionEndSequenceRender";
pub const ACTION_GET_REGION_OF_DEFINITION: &[u8] = b"OfxImageEffectActionGetRegionOfDefinition";
pub const ACTION_GET_REGIONS_OF_INTEREST: &[u8] = b"OfxImageEffectActionGetRegionsOfInterest";
pub const ACTION_GET_FRAMES_NEEDED: &[u8] = b"OfxImageEffectActionGetFramesNeeded";
pub const ACTION_GET_CLIP_PREFERENCES: &[u8] = b"OfxImageEffectActionGetClipPreferences";
pub const ACTION_IS_IDENTITY: &[u8] = b"OfxImageEffectActionIsIdentity";
pub const ACTION_GET_TIME_DOMAIN: &[u8] = b"OfxImageEffectActionGetTimeDomain";

// --- Generic properties -----------------------------------------------------

pub const PROP_TYPE: &CStr = c"OfxPropType";
pub const PROP_NAME: &CStr = c"OfxPropName";
pub const PROP_LABEL: &CStr = c"OfxPropLabel";
pub const PROP_SHORT_LABEL: &CStr = c"OfxPropShortLabel";
pub const PROP_LONG_LABEL: &CStr = c"OfxPropLongLabel";
pub const PROP_VERSION_LABEL: &CStr = c"OfxPropVersionLabel";
pub const PROP_PLUGIN_DESCRIPTION: &CStr = c"OfxPropPluginDescription";
pub const PROP_TIME: &CStr = c"OfxPropTime";
pub const PROP_INSTANCE_DATA: &CStr = c"OfxPropInstanceData";
pub const PROP_CHANGE_REASON: &CStr = c"OfxPropChangeReason";
pub const TYPE_CLIP: &CStr = c"OfxTypeClip";
pub const CHANGE_TIME: &CStr = c"OfxChangeTime";
pub const PROP_IS_INTERACTIVE: &CStr = c"OfxPropIsInteractive";

// --- Image effect / plugin descriptor properties ----------------------------

pub const IE_PROP_SUPPORTED_CONTEXTS: &CStr = c"OfxImageEffectPropSupportedContexts";
pub const IE_PROP_SUPPORTED_PIXEL_DEPTHS: &CStr = c"OfxImageEffectPropSupportedPixelDepths";
pub const IE_PROP_CONTEXT: &CStr = c"OfxImageEffectPropContext";
pub const IE_PROP_PLUGIN_GROUPING: &CStr = c"OfxImageEffectPluginPropGrouping";
pub const IE_PROP_RENDER_THREAD_SAFETY: &CStr = c"OfxImageEffectPluginRenderThreadSafety";
pub const IE_PROP_HOST_FRAME_THREADING: &CStr = c"OfxImageEffectPluginPropHostFrameThreading";
pub const IE_PROP_SUPPORTS_TILES: &CStr = c"OfxImageEffectPropSupportsTiles";
pub const IE_PROP_SUPPORTS_MULTI_RESOLUTION: &CStr = c"OfxImageEffectPropSupportsMultiResolution";
pub const IE_PROP_TEMPORAL_CLIP_ACCESS: &CStr = c"OfxImageEffectPropTemporalClipAccess";
pub const IE_PROP_SUPPORTS_MULTIPLE_CLIP_DEPTHS: &CStr =
    c"OfxImageEffectPropMultipleClipDepths";
pub const IE_PROP_SUPPORTS_MULTIPLE_CLIP_PARS: &CStr =
    c"OfxImageEffectPropSupportsMultipleClipPARs";
pub const IE_PROP_FIELD_RENDER_TWICE_ALWAYS: &CStr = c"OfxImageEffectPluginPropFieldRenderTwiceAlways";
pub const IE_PROP_SEQUENTIAL_RENDER: &CStr = c"OfxImageEffectInstancePropSequentialRender";
pub const IE_PROP_FRAME_VARYING: &CStr = c"OfxImageEffectFrameVarying";

// --- Render action properties -----------------------------------------------

pub const IE_PROP_RENDER_WINDOW: &CStr = c"OfxImageEffectPropRenderWindow";
pub const IE_PROP_RENDER_SCALE: &CStr = c"OfxImageEffectPropRenderScale";
pub const IE_PROP_FIELD_TO_RENDER: &CStr = c"OfxImageEffectPropFieldToRender";
pub const IE_PROP_SEQUENTIAL_RENDER_STATUS: &CStr = c"OfxImageEffectPropSequentialRenderStatus";
pub const IE_PROP_INTERACTIVE_RENDER_STATUS: &CStr = c"OfxImageEffectPropInteractiveRenderStatus";
pub const IE_PROP_RENDER_QUALITY_DRAFT: &CStr = c"OfxImageEffectPropRenderQualityDraft";
pub const IE_PROP_FRAME_RANGE: &CStr = c"OfxImageEffectPropFrameRange";
pub const IE_PROP_FRAME_STEP: &CStr = c"OfxImageEffectPropFrameStep";
pub const IE_PROP_REGION_OF_INTEREST: &CStr = c"OfxImageEffectPropRegionOfInterest";
pub const IE_PROP_REGION_OF_DEFINITION: &CStr = c"OfxImageEffectPropRegionOfDefinition";
pub const IE_PROP_PROJECT_SIZE: &CStr = c"OfxImageEffectPropProjectSize";
pub const IE_PROP_PROJECT_OFFSET: &CStr = c"OfxImageEffectPropProjectOffset";
pub const IE_PROP_PROJECT_EXTENT: &CStr = c"OfxImageEffectPropProjectExtent";
// The string really has no "Project" in it.
pub const IE_PROP_PROJECT_PIXEL_ASPECT_RATIO: &CStr = c"OfxImageEffectPropPixelAspectRatio";
pub const IE_PROP_FRAME_RATE: &CStr = c"OfxImageEffectPropFrameRate";

/// `GetRegionsOfInterest` / `GetFramesNeeded` build their out-args property
/// names by appending the clip name to these stems.
pub const CLIP_PROP_ROI_STEM: &str = "OfxImageClipPropRoI_";
pub const CLIP_PROP_FRAME_RANGE_STEM: &str = "OfxImageClipPropFrameRange_";

// --- Contexts ---------------------------------------------------------------

pub const CONTEXT_FILTER: &CStr = c"OfxImageEffectContextFilter";
pub const CONTEXT_GENERAL: &CStr = c"OfxImageEffectContextGeneral";

// --- Thread safety ----------------------------------------------------------

pub const RENDER_UNSAFE: &CStr = c"OfxImageEffectRenderUnsafe";
pub const RENDER_INSTANCE_SAFE: &CStr = c"OfxImageEffectRenderInstanceSafe";
pub const RENDER_FULLY_SAFE: &CStr = c"OfxImageEffectRenderFullySafe";

// --- Clips ------------------------------------------------------------------

pub const CLIP_SOURCE: &CStr = c"Source";
pub const CLIP_OUTPUT: &CStr = c"Output";

pub const CLIP_PROP_CONNECTED: &CStr = c"OfxImageClipPropConnected";
/// Two doubles on a clip *instance*: the first and last frame the clip can be
/// asked for. The panorama clamps its span to this so a walk off the end of the
/// media is not mistaken for a cut.
pub const CLIP_PROP_FRAME_RANGE: &CStr = c"OfxImageEffectPropFrameRange";
pub const CLIP_PROP_CONTINUOUS_SAMPLES: &CStr = c"OfxImageClipPropContinuousSamples";
pub const CLIP_PROP_UNMAPPED_COMPONENTS: &CStr = c"OfxImageClipPropUnmappedComponents";
pub const CLIP_PROP_OPTIONAL: &CStr = c"OfxImageClipPropOptional";
pub const CLIP_PROP_IS_MASK: &CStr = c"OfxImageClipPropIsMask";
pub const CLIP_PROP_FIELD_EXTRACTION: &CStr = c"OfxImageClipPropFieldExtraction";

pub const IE_PROP_SUPPORTED_COMPONENTS: &CStr = c"OfxImageEffectPropSupportedComponents";
pub const CLIP_PROP_ROI_SOURCE: &CStr = c"OfxImageClipPropRoI_Source";
pub const CLIP_PROP_FRAME_RANGE_SOURCE: &CStr = c"OfxImageClipPropFrameRange_Source";
pub const CLIP_PROP_CONTINUOUS_SAMPLES_OUTPUT: &CStr =
    c"OfxImageClipPropContinuousSamples_Output";
pub const CLIP_PROP_CONTINUOUS_SAMPLES_SOURCE: &CStr =
    c"OfxImageClipPropContinuousSamples_Source";

pub const IE_PROP_PIXEL_DEPTH: &CStr = c"OfxImageEffectPropPixelDepth";
pub const IE_PROP_COMPONENTS: &CStr = c"OfxImageEffectPropComponents";
pub const IE_PROP_PRE_MULTIPLICATION: &CStr = c"OfxImageEffectPropPreMultiplication";

pub const IMAGE_PROP_DATA: &CStr = c"OfxImagePropData";
pub const IMAGE_PROP_BOUNDS: &CStr = c"OfxImagePropBounds";
pub const IMAGE_PROP_ROD: &CStr = c"OfxImagePropRegionOfDefinition";
pub const IMAGE_PROP_ROW_BYTES: &CStr = c"OfxImagePropRowBytes";
pub const IMAGE_PROP_FIELD: &CStr = c"OfxImagePropField";
pub const IMAGE_PROP_PIXEL_ASPECT_RATIO: &CStr = c"OfxImagePropPixelAspectRatio";
pub const IMAGE_EFFECT_PROP_PIXEL_ASPECT_RATIO: &CStr = c"OfxImageEffectPropPixelAspectRatio";

// --- Bit depths / components ------------------------------------------------

pub const BIT_DEPTH_NONE: &CStr = c"OfxBitDepthNone";
pub const BIT_DEPTH_BYTE: &CStr = c"OfxBitDepthByte";
pub const BIT_DEPTH_SHORT: &CStr = c"OfxBitDepthShort";
pub const BIT_DEPTH_FLOAT: &CStr = c"OfxBitDepthFloat";

pub const COMPONENT_RGBA: &CStr = c"OfxImageComponentRGBA";
pub const COMPONENT_RGB: &CStr = c"OfxImageComponentRGB";
pub const COMPONENT_ALPHA: &CStr = c"OfxImageComponentAlpha";
pub const COMPONENT_NONE: &CStr = c"OfxImageComponentNone";

pub const IMAGE_OPAQUE: &CStr = c"OfxImageOpaque";
pub const IMAGE_PRE_MULTIPLIED: &CStr = c"OfxImageAlphaPremultiplied";
pub const IMAGE_UNPRE_MULTIPLIED: &CStr = c"OfxImageAlphaUnPremultiplied";

// --- Parameters -------------------------------------------------------------

pub const PARAM_TYPE_INTEGER: &CStr = c"OfxParamTypeInteger";
pub const PARAM_TYPE_DOUBLE: &CStr = c"OfxParamTypeDouble";
pub const PARAM_TYPE_BOOLEAN: &CStr = c"OfxParamTypeBoolean";
pub const PARAM_TYPE_CHOICE: &CStr = c"OfxParamTypeChoice";
pub const PARAM_TYPE_GROUP: &CStr = c"OfxParamTypeGroup";
pub const PARAM_TYPE_PAGE: &CStr = c"OfxParamTypePage";
pub const PARAM_TYPE_DOUBLE2D: &CStr = c"OfxParamTypeDouble2D";

pub const PARAM_PROP_DEFAULT: &CStr = c"OfxParamPropDefault";
pub const PARAM_PROP_MIN: &CStr = c"OfxParamPropMin";
pub const PARAM_PROP_MAX: &CStr = c"OfxParamPropMax";
pub const PARAM_PROP_DISPLAY_MIN: &CStr = c"OfxParamPropDisplayMin";
pub const PARAM_PROP_DISPLAY_MAX: &CStr = c"OfxParamPropDisplayMax";
pub const PARAM_PROP_HINT: &CStr = c"OfxParamPropHint";
pub const PARAM_PROP_SCRIPT_NAME: &CStr = c"OfxParamPropScriptName";
pub const PARAM_PROP_PARENT: &CStr = c"OfxParamPropParent";
pub const PARAM_PROP_PAGE_CHILD: &CStr = c"OfxParamPropPageChild";
pub const PARAM_PROP_CHOICE_OPTION: &CStr = c"OfxParamPropChoiceOption";
pub const PARAM_PROP_DOUBLE_TYPE: &CStr = c"OfxParamPropDoubleType";
pub const PARAM_PROP_INCREMENT: &CStr = c"OfxParamPropIncrement";
pub const PARAM_PROP_DIGITS: &CStr = c"OfxParamPropDigits";
pub const PARAM_PROP_ANIMATES: &CStr = c"OfxParamPropAnimates";
pub const PARAM_PROP_EVALUATE_ON_CHANGE: &CStr = c"OfxParamPropEvaluateOnChange";

pub const PARAM_DOUBLE_TYPE_PLAIN: &CStr = c"OfxParamDoubleTypePlain";
pub const PARAM_DOUBLE_TYPE_ANGLE: &CStr = c"OfxParamDoubleTypeAngle";
pub const PARAM_DOUBLE_TYPE_SCALE: &CStr = c"OfxParamDoubleTypeScale";
pub const PARAM_DOUBLE_TYPE_XY_ABSOLUTE: &CStr = c"OfxParamDoubleTypeXYAbsolute";
